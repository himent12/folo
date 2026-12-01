import { describe, expect, it, vi } from 'vitest';
import {
  computed, createContext, createRoot, effect, flush, getContext, memo, onCleanup,
  onMount, renderEffect, setContext, signal, tick, untrack, watchedSignal,
} from './core';
import { createComponent } from './component';
import { compareJobs, sortJobs, type TreeNode } from './flushOrder';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('signal & computed', () => {
  it('reads, writes, updates with a function, skips equal writes, and honours equals: false', () => {
    const s = signal(1);
    expect(s.get()).toBe(1);
    s.set(2);
    expect(s.peek()).toBe(2);
    s.set((v) => v + 1);
    expect(s.get()).toBe(3);

    const runs = vi.fn();
    env.root(() => effect(() => runs(s.get())));
    flush();
    s.set(3);
    flush();
    expect(runs).toHaveBeenCalledTimes(1);

    const raw = signal({ n: 1 }, { equals: false });
    const rawRuns = vi.fn();
    env.root(() => effect(() => rawRuns(raw.get())));
    flush();
    raw.set(raw.peek());
    flush();
    expect(rawRuns).toHaveBeenCalledTimes(2);
  });

  it('computed is lazy, memoized, glitch-free across diamonds, and stops unchanged downstream effects', () => {
    const s = signal(1);
    const fn = vi.fn(() => s.get() * 2);
    const c = computed(fn);
    expect(fn).not.toHaveBeenCalled();
    expect(c.get()).toBe(2);
    expect(c.get()).toBe(2);
    expect(fn).toHaveBeenCalledTimes(1);
    s.set(2);
    expect(fn).toHaveBeenCalledTimes(1);
    expect(c.get()).toBe(4);
    expect(fn).toHaveBeenCalledTimes(2);

    const a = signal(1);
    const b = computed(() => a.get() + 1);
    const m = computed(() => a.get() * 10);
    const d = vi.fn(() => `${b.get()}/${m.get()}`);
    const dc = computed(d);
    const seen = env.watch(() => dc.get());
    a.set(2);
    a.set(3);
    flush();
    expect(seen).toEqual(['2/10', '4/30']);
    expect(d).toHaveBeenCalledTimes(2);

    const n = signal(1);
    const parity = computed(() => n.get() % 2);
    const parityRuns = vi.fn();
    env.root(() => effect(() => parityRuns(parity.get())));
    flush();
    n.set(3);
    flush();
    expect(parityRuns).toHaveBeenCalledTimes(1);
    n.set(4);
    flush();
    expect(parityRuns).toHaveBeenCalledTimes(2);
  });

  it('drops unread dependencies, rethrows errors until a source changes, and detects cycles', () => {
    const which = signal(true);
    const a = signal(1);
    const b = signal(2);
    const fn = vi.fn(() => (which.get() ? a.get() : b.get()));
    const c = computed(fn);
    env.watch(() => c.get());
    which.set(false);
    flush();
    const count = fn.mock.calls.length;
    a.set(10);
    flush();
    expect(fn.mock.calls.length).toBe(count);
    b.set(20);
    flush();
    expect(c.peek()).toBe(20);

    const z = signal(0);
    const errC = computed(() => {
      if (z.get() === 0) throw new Error('zero');
      return z.get();
    });
    expect(() => errC.get()).toThrow('zero');
    expect(() => errC.get()).toThrow('zero');
    z.set(1);
    expect(errC.get()).toBe(1);

    const cyc: { get(): number } = computed((): number => cyc.get() + 1);
    expect(() => cyc.get()).toThrow();
  });

  it('clears stale NOTIFIED flags when a non-owning computed loses its last subscriber before flush', () => {
    const s = signal(1);
    const doubled = computed(() => s.get() * 2);
    const seen1 = env.watch(() => doubled.get());
    expect(seen1).toEqual([2]);

    s.set(2);
    seen1.dispose();
    flush();

    const seen2 = env.watch(() => doubled.get());
    expect(seen2).toEqual([4]);
    s.set(3);
    flush();
    expect(seen2).toEqual([4, 6]);
  });
});

describe('effects', () => {
  it('run after a microtask or flush(), render before user, and effect.pre synchronously before render', async () => {
    const s = signal(1);
    const seen: number[] = [];
    env.root(() => effect(() => void seen.push(s.get())));
    expect(seen).toEqual([]);
    await Promise.resolve();
    expect(seen).toEqual([1]);
    s.set(2);
    await tick();
    expect(seen).toEqual([1, 2]);

    const s2 = signal(0);
    const order: string[] = [];
    env.root(() => {
      effect(() => void order.push(`user ${s2.get()}`));
      effect.pre(() => void order.push(`pre ${s2.get()}`));
      renderEffect(() => void order.push(`render ${s2.get()}`));
    });
    expect(order).toEqual(['pre 0', 'render 0']);
    flush();
    s2.set(1);
    flush();
    expect(order).toEqual(['pre 0', 'render 0', 'user 0', 'pre 1', 'render 1', 'user 1']);
  });

  it('runs cleanups children-first, parents before children, and disposes children on parent re-run', () => {
    const s = signal(0);
    const log: string[] = [];
    const dispose = env.root(() => {
      effect(() => {
        const v = s.get();
        effect(() => () => log.push(`child ${v} cleanup`));
        return () => log.push(`cleanup ${v}`);
      });
    });
    flush();
    s.set(1);
    flush();
    expect(log).toEqual(['child 0 cleanup', 'cleanup 0']);
    dispose();
    expect(log).toEqual(['child 0 cleanup', 'cleanup 0', 'child 1 cleanup', 'cleanup 1']);
    s.set(2);
    flush();
    expect(log).toHaveLength(4);

    const p = signal(0);
    const pLog: string[] = [];
    env.root(() =>
      effect(() => {
        const v = p.get();
        pLog.push(`parent ${v}`);
        effect(() => void pLog.push(`child ${v} sees ${p.get()}`));
      }),
    );
    flush();
    p.set(1);
    flush();
    expect(pLog).toEqual(['parent 0', 'child 0 sees 0', 'parent 1', 'child 1 sees 1']);
  });

  it('settles chained writes, throws on infinite loops, and supports untrack, onMount, and onCleanup', () => {
    const a = signal(1);
    const b = signal(0);
    env.root(() => effect(() => b.set(a.get() * 2)));
    const seen = env.watch(() => b.get());
    a.set(2);
    flush();
    expect(seen.at(-1)).toBe(4);

    const loop = signal(0);
    env.root(() => effect(() => loop.set(loop.get() + 1)));
    expect(() => flush()).toThrow(/1000/);

    const x = signal(1);
    const y = signal(1);
    const runs = vi.fn();
    env.root(() => effect(() => runs(x.get() + untrack(() => y.get()))));
    flush();
    y.set(2);
    flush();
    expect(runs).toHaveBeenCalledTimes(1);
    x.set(2);
    flush();
    expect(runs).toHaveBeenLastCalledWith(4);

    const mSig = signal(0);
    const mLog: string[] = [];
    const dMount = env.root(() => {
      onMount(() => {
        mLog.push(`mount ${mSig.get()}`);
        return () => mLog.push('unmount');
      });
    });
    flush();
    mSig.set(1);
    flush();
    dMount();
    expect(mLog).toEqual(['mount 0', 'unmount']);

    const fn = vi.fn();
    createRoot((d) => {
      onCleanup(fn);
      d();
    });
    expect(fn).toHaveBeenCalledOnce();
  });

  it('rolls back partial onCleanup callbacks and child effects when an effect throws, then recovers', () => {
    const fail = signal(true);
    const childTick = signal(0);
    const events: string[] = [];

    const stop = env.root(() => {
      effect(() => {
        const shouldFail = fail.get();
        events.push(`outer:start:${shouldFail}`);
        onCleanup(() => events.push(`outer:cleanup:${shouldFail}`));
        effect(() => {
          events.push(`child:run:${shouldFail}:${childTick.get()}`);
          return () => events.push(`child:cleanup:${shouldFail}`);
        });
        if (shouldFail) throw new Error('outer boom');
        events.push('outer:done');
      });
    });

    expect(() => flush()).toThrow('outer boom');
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true']);

    childTick.set(1);
    flush();
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true']);

    fail.set(false);
    flush();
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true', 'outer:start:false', 'outer:done', 'child:run:false:1']);

    stop();
    expect(events).toEqual([
      'outer:start:true', 'outer:cleanup:true', 'outer:start:false', 'outer:done',
      'child:run:false:1', 'child:cleanup:false', 'outer:cleanup:false',
    ]);
  });
});

describe('context, memo & steady-state links', () => {
  it('scopes context to components and applies createContext defaults', () => {
    const KEY = Symbol();
    let inChild: unknown;
    let inSibling: unknown;
    const Child = () => ((inChild = getContext(KEY)), null);
    const Parent = () => (setContext(KEY, 'parent'), createComponent(Child, {}), null);
    const Sibling = () => ((inSibling = getContext(KEY)), null);
    env.root(() => {
      createComponent(Parent, {});
      createComponent(Sibling, {});
    });
    expect(inChild).toBe('parent');
    expect(inSibling).toBeUndefined();

    const Theme = createContext('dark');
    let seen = '';
    env.root(() => {
      seen = Theme.get();
      createComponent(() => {
        Theme.set('light');
        createComponent(() => ((seen += ' ' + Theme.get()), null), {});
        return null;
      }, {});
    });
    expect(seen).toBe('dark light');
  });

  it('memo owns what it creates and steady-state effect re-runs reuse dependency links without allocating', () => {
    const s = signal(0);
    const cleanups: number[] = [];
    let creations = 0;
    let read!: () => number;
    env.root(() => {
      read = memo(() => {
        const v = s.get();
        creations++;
        onCleanup(() => cleanups.push(v));
        return v;
      });
    });
    expect(read()).toBe(0);
    expect(read()).toBe(0);
    expect(creations).toBe(1);
    s.set(1);
    expect(read()).toBe(1);
    expect(cleanups).toEqual([0]);

    const a = signal(1);
    const b = signal(2);
    env.root(() => effect(() => void (a.get(), b.get())));
    flush();
    const link = (a as unknown as { _targets: unknown })._targets;
    for (let i = 0; i < 5; i++) {
      a.set(a.peek() + 1);
      flush();
    }
    expect((a as unknown as { _targets: unknown })._targets).toBe(link);
  });
});

describe('flushOrder', () => {
  const refPath = (n: TreeNode): number[] => {
    const out: number[] = [];
    for (let o: TreeNode | null = n; o !== null; o = o._parent) out.push(o._id);
    return out.reverse();
  };
  const refCompare = (a: TreeNode, b: TreeNode): number => {
    const pa = refPath(a);
    const pb = refPath(b);
    for (let i = 0, len = Math.min(pa.length, pb.length); i < len; i++) if (pa[i] !== pb[i]) return pa[i]! - pb[i]!;
    return pa.length - pb.length;
  };

  it('matches lexicographic path order across depths, separate roots, and shared-id memo branches', () => {
    const mk = (id: number, parent: TreeNode | null): TreeNode => ({ _id: id, _parent: parent, _depth: parent === null ? 0 : parent._depth + 1 });
    const r1 = mk(1, null), r2 = mk(2, null);
    const topMemo = mk(12, null), topMemoRoot = mk(12, null), topMemoChild = mk(13, topMemoRoot);
    const a = mk(3, r1), b = mk(4, r1);
    const m = mk(5, a), mRoot1 = mk(5, a), mRoot2 = mk(5, a);
    const mChild1 = mk(6, mRoot1), mChild2 = mk(7, mRoot2), mDeep = mk(8, mChild2);
    const bShared = mk(5, b), bSharedChild = mk(6, bShared), bChild = mk(9, b);
    const r2Child = mk(10, r2), r2Grand = mk(11, r2Child);
    const nodes = [r1, r2, topMemo, topMemoRoot, topMemoChild, a, b, m, mRoot1, mRoot2, mChild1, mChild2, mDeep, bShared, bSharedChild, bChild, r2Child, r2Grand];

    for (const x of nodes) for (const y of nodes) expect(compareJobs(x, y)).toBe(refCompare(x, y));

    const pairOrdered = [m, mDeep];
    sortJobs(pairOrdered);
    expect(pairOrdered).toEqual([m, mDeep]);

    const pairReversed = [mDeep, m];
    sortJobs(pairReversed);
    expect(pairReversed).toEqual([m, mDeep]);

    const reversed = [...nodes].reverse();
    sortJobs(reversed);
    expect(reversed).toEqual([...nodes].sort(refCompare));

    const ordered = [...reversed];
    sortJobs(ordered);
    expect(ordered).toEqual(reversed);
  });

  it('flushes sibling, nested unattached root, and memo-branch effects in strict tree order', () => {
    const s = signal(0);
    const show = signal(true);
    const log: string[] = [];
    env.root(() => {
      const branch = memo(() => {
        if (!show.get()) return null;
        renderEffect(() => void log.push(`memo-branch ${s.get()}`));
        return 1;
      });
      renderEffect(() => void branch());
      env.root(() => renderEffect(() => void log.push(`nested-root ${s.get()}`)));
      renderEffect(() => void log.push(`tail-sibling ${s.get()}`));
    });
    flush();

    show.set(false);
    flush();
    show.set(true);
    flush();
    log.length = 0;

    s.set(1);
    flush();
    expect(log).toEqual(['memo-branch 1', 'nested-root 1', 'tail-sibling 1']);
  });

  it('evaluates an owning memo before effects inside its branch even when the branch effect queues first', () => {
    const cond = signal(false);
    const log: string[] = [];
    env.root(() => {
      const branch = memo(() => {
        const on = cond.get();
        log.push(`memo ${on}`);
        if (on) renderEffect(() => void log.push(`inner ${cond.get()}`));
        return on;
      });
      renderEffect(() => void branch());
    });
    flush();
    cond.set(true);
    flush();
    expect(log).toEqual(['memo false', 'memo true', 'inner true']);
    log.length = 0;
    cond.set(false);
    flush();
    expect(log).toEqual(['memo false']);
  });
});

describe('scheduler, component deferral & memo cleanup recovery', () => {
  it('reuses flush buffers across steady-state and burst (>256) flushes without losing updates', () => {
    const sigs = Array.from({ length: 300 }, (_, i) => signal(i));
    let renderTotal = 0;
    let userTotal = 0;
    env.root(() => {
      for (const s of sigs) {
        renderEffect(() => { renderTotal += s.get(); });
        effect(() => { userTotal += s.get(); });
      }
    });
    flush();
    expect(renderTotal).toBe((299 * 300) / 2);
    expect(userTotal).toBe((299 * 300) / 2);

    renderTotal = userTotal = 0;
    for (let i = 0; i < sigs.length; i++) sigs[i]!.set(i + 1);
    flush();
    expect(renderTotal).toBe((300 * 301) / 2);
    expect(userTotal).toBe((300 * 301) / 2);

    for (let step = 0; step < 50; step++) {
      renderTotal = userTotal = 0;
      sigs[0]!.set(step + 10);
      flush();
      expect(renderTotal).toBe(step + 10);
      expect(userTotal).toBe(step + 10);
    }
  });

  it('defers component effects in order, skips empty deferral cleanly, and restores state on throw', () => {
    const log: string[] = [];
    const Leaf = (p: { id: string }) => (log.push(`render:${p.id}`), null);
    const WithEffect = (p: { id: string }) => {
      log.push(`render:${p.id}`);
      effect(() => void log.push(`effect:${p.id}`));
      createComponent(Leaf, { id: `${p.id}-leaf` });
      return null;
    };
    const Failing = () => {
      effect(() => void log.push('never'));
      throw new Error('boom');
    };
    env.root(() => {
      createComponent(WithEffect, { id: 'a' });
      expect(() => createComponent(Failing, {})).toThrow('boom');
      createComponent(WithEffect, { id: 'b' });
    });
    flush();
    expect(log).toEqual(['render:a', 'render:a-leaf', 'render:b', 'render:b-leaf', 'effect:a', 'effect:b']);
  });

  it('disposes partial effects, cleanups, and subscriptions when createRoot initializer throws', () => {
    let subs = 0;
    const s = watchedSignal(1, (on) => (subs += on ? 1 : -1));
    const cleaned = vi.fn();
    const runs = vi.fn();
    expect(() =>
      createRoot(() => {
        onCleanup(cleaned);
        renderEffect(() => runs(s.get()));
        effect(() => runs(s.get()));
        throw new Error('root-init-boom');
      }),
    ).toThrow('root-init-boom');
    expect(cleaned).toHaveBeenCalledTimes(1);
    expect(runs).toHaveBeenCalledTimes(1);
    expect(subs).toBe(0);
    s.set(2);
    flush();
    expect(runs).toHaveBeenCalledTimes(1);
    expect(subs).toBe(0);
  });

  it('recovers when a memo branch cleanup throws, writes a dependency before throwing, or skips a dirty upstream computed', () => {
    // 1. Plain throwing cleanup recovers on next source change.
    const branch = signal(1);
    let throwOnce = true;
    const cleanups: number[] = [];
    let read!: () => number;
    const stop = env.root(() => {
      read = memo(() => {
        const b = branch.get();
        onCleanup(() => {
          cleanups.push(b);
          if (b === 1 && throwOnce) {
            throwOnce = false;
            throw new Error('memo-cleanup-boom');
          }
        });
        return b * 10;
      });
    });
    expect(read()).toBe(10);
    branch.set(2);
    expect(() => read()).toThrow('memo-cleanup-boom');
    expect(cleanups).toEqual([1]);
    branch.set(3);
    expect(read()).toBe(30);
    stop();
    expect(cleanups).toEqual([1, 3]);

    // 2. Cleanup mutating tracked dependency before throwing (direct read & nested computed).
    const makeWriteThrowMemo = (msg: string) => {
      const dep = signal(1);
      let armed = true;
      let r!: () => number;
      env.root(() => {
        r = memo(() => {
          const v = dep.get();
          onCleanup(() => {
            if (v === 1 && armed) {
              armed = false;
              dep.set(3);
              throw new Error(msg);
            }
          });
          return v * 10;
        });
      });
      return { dep, read: r };
    };
    const direct = makeWriteThrowMemo('cleanup-write-boom');
    expect(direct.read()).toBe(10);
    direct.dep.set(2);
    expect(() => direct.read()).toThrow('cleanup-write-boom');
    expect(direct.read()).toBe(30);

    const nested = makeWriteThrowMemo('nested-cleanup-write-boom');
    const outer = computed(() => nested.read());
    expect(outer.get()).toBe(10);
    nested.dep.set(2);
    expect(outer.get()).toBe(30);

    // 3. Tracked memo reads s1 + computed(s2): s1 short-circuits needsToRecompute, cleanup throws, later s2 write recovers;
    //    and variant where cleanup itself writes s2 before throwing so memo requeues in the same flush.
    for (const writeInCleanup of [false, true]) {
      const s1 = signal(1);
      const s2 = signal(1);
      const d2 = computed(() => s2.get() * 10);
      let armed = true;
      const seen: number[] = [];
      env.root(() => {
        const m = memo(() => {
          const a = s1.get();
          const b = d2.get();
          onCleanup(() => {
            if (armed) {
              armed = false;
              if (writeInCleanup) s2.set(3);
              throw new Error(writeInCleanup ? 'upstream-write-boom' : 'upstream-notified-boom');
            }
          });
          return a + b;
        });
        effect(() => void seen.push(m()));
      });
      flush();
      expect(seen).toEqual([11]);
      s1.set(2);
      s2.set(2);
      if (writeInCleanup) {
        flush();
        expect(seen).toEqual([11, 32]);
      } else {
        expect(() => flush()).toThrow('upstream-notified-boom');
        s2.set(3);
        flush();
        expect(seen).toEqual([11, 32]);
      }
    }
  });
});
