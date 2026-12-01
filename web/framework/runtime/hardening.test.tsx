// @vitest-environment happy-dom
// Hardening tests for fw scheduler batching, deterministic disposal/cleanup, delegated multi-root lifecycles,
// keyed list SameValueZero/exception/cleanup recovery, single-node outros, actions, spread, transitions, and deep().
import { describe, expect, it, vi } from 'vitest';
import {
  batch, computed, createRoot, dispose, effect, flush, getOwner, memo, onCleanup,
  onMount, renderEffect, runWithOwner, signal, watchedSignal, type Owner,
} from './core';
import { use } from './bind';
import { createComponent } from './component';
import { insert, setLeave } from './dom';
import { delegateEvents, delegateRoot, setDelegated } from './events';
import { For, Index, Show } from './flow';
import { deep } from './reactivity';
import { render as rawRender } from './render';
import { spread } from './spread';
import { transition } from './transition';
import { expectSameNodes, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('batch() scheduler hardening', () => {
  it('defers flush() across nested batches and restores batchDepth on throw', () => {
    const a = signal(1), b = signal(10);
    const sum = computed(() => a.get() + b.get());
    const seen = env.watch(() => sum.get());
    expect(seen).toEqual([11]);

    batch(() => {
      a.set(2);
      expect(sum.get()).toBe(12);
      flush();
      expect(seen).toEqual([11]);
      batch(() => {
        b.set(20);
        flush();
        expect(seen).toEqual([11]);
      });
      expect(seen).toEqual([11]);
      a.set(3);
    });
    expect(seen).toEqual([11, 23]);

    const s = signal(0);
    const seen2 = env.watch(() => s.get());
    expect(() => batch(() => { s.set(1); flush(); throw new Error('batch-boom'); })).toThrow('batch-boom');
    flush();
    expect(seen2).toEqual([0, 1]);
  });
});

describe('deterministic owner disposal & cleanup', () => {
  it('unsubscribes sources and runs returned cleanup on mid-run self-disposal, and skips re-run when cleanup disposes root', () => {
    const subs = { a: 0, b: 0, c: 0 };
    const a = watchedSignal(1, (on) => (subs.a += on ? 1 : -1));
    const b = watchedSignal(2, (on) => (subs.b += on ? 1 : -1));
    const c = watchedSignal(3, (on) => (subs.c += on ? 1 : -1));
    const cleaned = vi.fn();

    const otherSeen = env.watch(() => a.get() + b.get() + c.get());
    env.root((stopSelf) => {
      effect(() => {
        const av = a.get(), bv = b.get();
        if (av === 2) {
          stopSelf();
          void c.get();
          return cleaned;
        }
        return () => void bv;
      });
    });
    flush();
    expect([subs, otherSeen]).toEqual([{ a: 1, b: 1, c: 1 }, [6]]);

    a.set(2); flush();
    expect(cleaned).toHaveBeenCalledTimes(1);
    otherSeen.dispose();
    expect(subs).toEqual({ a: 0, b: 0, c: 0 });

    const fresh = env.watch(() => a.get() + b.get() + c.get());
    b.set(20); c.set(30); flush();
    expect(fresh).toEqual([7, 52]);
    fresh.dispose();
    expect(subs).toEqual({ a: 0, b: 0, c: 0 });

    // Cleanup disposing root prevents body re-run.
    const s = signal(0), runs = vi.fn();
    env.root((stop) => {
      effect(() => (runs(s.get()), () => stop()));
    });
    flush();
    s.set(1); flush();
    expect(runs).toHaveBeenCalledTimes(1);
  });

  it('handles disposed owners, DISPOSED propagation through attach(), ambient owner isolation, and throw rollbacks', () => {
    // 1. Already-disposed owner runs onCleanup immediately and skips zombie effects.
    let deadOwner: Owner | null = null;
    env.root((d) => { deadOwner = getOwner(); d(); });
    const lateCleanup = vi.fn(), zombieEffect = vi.fn(), zombieRender = vi.fn(), s = signal(1);
    runWithOwner(deadOwner, () => {
      onCleanup(lateCleanup);
      effect(() => zombieEffect(s.get()));
      renderEffect(() => zombieRender(s.get()));
    });
    flush(); s.set(2); flush();
    expect([lateCleanup.mock.calls.length, zombieEffect.mock.calls.length, zombieRender.mock.calls.length]).toEqual([1, 0, 0]);

    // 2. Dead memo rendering child component propagates DISPOSED without leaking effects or subscriptions.
    let subs = 0;
    const ws = watchedSignal(1, (on) => (subs += on ? 1 : -1));
    const dep = signal(0), childRuns = vi.fn(), childMounted = vi.fn();
    const Child = () => (renderEffect(() => childRuns(ws.get())), onMount(childMounted), null);
    let retained!: () => unknown;
    const stopMemo = env.root(() => {
      retained = memo(() => {
        const v = dep.get();
        if (v > 0) createComponent(Child, {});
        return v;
      });
    });
    expect(retained()).toBe(0);
    stopMemo();
    dep.set(1); expect(retained()).toBe(1);
    flush(); ws.set(2); flush();
    expect([subs, childRuns.mock.calls.length, childMounted.mock.calls.length]).toEqual([0, 0, 0]);

    // 3. Cleanups run with owner === null so nested onCleanup cannot attach to an ambient owner.
    const leaked = vi.fn();
    let innerOwner: Owner | null = null;
    env.root(() => {
      createRoot((dInner) => {
        innerOwner = getOwner();
        onCleanup(() => { expect(getOwner()).toBeNull(); onCleanup(leaked); });
        return dInner;
      }, null);
      dispose(innerOwner!);
    })();
    expect(leaked).not.toHaveBeenCalled();

    // 4. Throwing component or memo disposes partial renderEffects and cleanups.
    const compCleaned = vi.fn(), compRuns = vi.fn();
    const Failing = () => {
      onCleanup(compCleaned);
      renderEffect(() => compRuns(ws.get()));
      throw new Error('component-boom');
    };
    env.root(() => expect(() => createComponent(Failing, {})).toThrow('component-boom'));
    expect([compCleaned.mock.calls.length, compRuns.mock.calls.length, subs]).toEqual([1, 1, 0]);
    ws.set(3); flush(); expect(compRuns).toHaveBeenCalledTimes(1);

    const memoCleaned = vi.fn(), memoRuns = vi.fn(), gate = signal(true);
    env.root(() => {
      const m = memo(() => {
        onCleanup(memoCleaned);
        renderEffect(() => memoRuns(ws.get()));
        if (gate.get()) throw new Error('memo-boom');
        return 'ok';
      });
      expect(() => m()).toThrow('memo-boom');
    });
    expect([memoCleaned.mock.calls.length, subs]).toEqual([1, 0]);
    ws.set(4); flush(); expect(memoRuns).toHaveBeenCalledTimes(1);
  });
});

describe('multi-root delegated events & render() cleanup', () => {
  it('keeps delegated events alive across co-mounted/idempotent unmounts and removes anchors when render throws', () => {
    const container = env.bodyDiv();
    let clicksA = 0, clicksB = 0, dblClicksA = 0;
    env.mount(() => <button id="a" onclick={() => clicksA++}>A</button>, container);
    const b = env.mount(() => <button id="b" onclick={() => clicksB++}>B</button>, container);
    container.querySelector<HTMLButtonElement>('#a')!.click();
    container.querySelector<HTMLButtonElement>('#b')!.click();
    expect([clicksA, clicksB]).toEqual([1, 1]);

    b.unmount(); b.unmount();
    const btnA = container.querySelector<HTMLButtonElement>('#a')!;
    btnA.click(); expect(clicksA).toBe(2);
    setDelegated(btnA, 'dblclick', () => dblClicksA++);
    delegateEvents(['dblclick']);
    btnA.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect(dblClicksA).toBe(1);

    // delegateRoot undo idempotency across sibling roots.
    const r1 = env.bodyDiv(), r2 = env.bodyDiv();
    const undo1 = delegateRoot(r1), undo2 = env.defer(delegateRoot(r2));
    let hits = 0;
    const btn = r2.appendChild(document.createElement('button'));
    setDelegated(btn, 'click', () => hits++);
    undo1(); undo1(); undo1();
    btn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(hits).toBe(1);
    undo2();

    // Anchor nodes removed when initial render throws.
    const host = document.createElement('div');
    expect(() => rawRender(() => { throw new Error('render-boom'); }, host)).toThrow('render-boom');
    expect(host.childNodes).toHaveLength(0);
  });
});

describe('For / Index keyed diff, cleanup resilience & single-node outros', () => {
  it('preserves row identity for NaN and -0/+0 keys across prefix, swap, and rotate paths', () => {
    const items = signal<{ k: number; label: string }[]>([{ k: Number.NaN, label: 'nan-0' }, { k: -0, label: 'zero-0' }, { k: 1, label: 'one-0' }]);
    let created = 0;
    const { container } = env.mount(() => (
      <ul><For each={items.get()} key={(x) => x.k}>{(item) => (created++, <li>{item().label}</li>)}</For></ul>
    ));
    flush();
    const [liNan, liZero, liOne] = [...container.querySelectorAll('li')];
    expect(created).toBe(3);

    items.set([{ k: Number.NaN, label: 'nan-1' }, { k: +0, label: 'zero-1' }, { k: 1, label: 'one-1' }]); flush();
    expectSameNodes([...container.querySelectorAll('li')], [liNan!, liZero!, liOne!]);
    expect([created, container.textContent]).toEqual([3, 'nan-1zero-1one-1']);

    items.set([{ k: 1, label: 'one-2' }, { k: 0, label: 'zero-2' }, { k: Number.NaN, label: 'nan-2' }]); flush();
    expectSameNodes([...container.querySelectorAll('li')], [liOne!, liZero!, liNan!]);
    expect(created).toBe(3);

    items.set([{ k: Number.NaN, label: 'nan-3' }, { k: 1, label: 'one-3' }, { k: -0, label: 'zero-3' }]); flush();
    expectSameNodes([...container.querySelectorAll('li')], [liNan!, liOne!, liZero!]);
    expect(created).toBe(3);
  });

  it('disposes partial rows on throw in For/Index (middle, append, grow) and recovers cleanly', () => {
    const cleanups: string[] = [];
    const list = signal(['a', 'b']);
    let failOn = 'bad';
    const v1 = env.mount(() => (
      <div>
        <For each={list.get()} key={(x) => x}>
          {(item) => {
            const v = item();
            onCleanup(() => cleanups.push(v));
            if (v === failOn) throw new Error(`row:${v}`);
            return <span>{v}</span>;
          }}
        </For>
      </div>
    ));
    flush();
    list.set(['x', 'bad', 'b']); expect(() => flush()).toThrow('row:bad');
    expect(cleanups).toEqual(expect.arrayContaining(['a', 'x']));
    failOn = ''; list.set(['b', 'c']); flush();
    expect(v1.container.textContent).toBe('bc');
    v1.unmount();
    expect([cleanups.filter((x) => x === 'a').length, cleanups.filter((x) => x === 'x').length]).toEqual([1, 1]);
    expect(cleanups).toEqual(expect.arrayContaining(['b', 'c']));

    // Failed multi-row pure append in For disposes earlier rows before user effects run.
    const mounted: string[] = [], disposed: string[] = [], appendList = signal(['a']);
    const v2 = env.mount(() => (
      <div>
        <For each={appendList.get()} key={(x) => x}>
          {(item) => {
            const v = item();
            onMount(() => void mounted.push(v));
            onCleanup(() => void disposed.push(v));
            if (v === 'bad') throw new Error('append-boom');
            return <span>{v}</span>;
          }}
        </For>
      </div>
    ));
    flush(); expect(mounted).toEqual(['a']);
    appendList.set(['a', 'x', 'bad']); expect(() => flush()).toThrow('append-boom');
    expect([disposed, mounted]).toEqual([['bad', 'x'], ['a']]);
    appendList.set(['a', 'ok']); flush();
    expect([v2.container.textContent, mounted]).toEqual(['aok', ['a', 'ok']]);

    // Index multi-row grow throw disposes earlier row before mount.
    const idxCleanups: number[] = [], idxMounts: number[] = [], idxList = signal(['ok']);
    const v3 = env.mount(() => (
      <div>
        <Index each={idxList.get()}>
          {(item, i) => {
            onCleanup(() => idxCleanups.push(i));
            onMount(() => void idxMounts.push(i));
            if (item() === 'boom') throw new Error('idx-boom');
            return <span>{item()}</span>;
          }}
        </Index>
      </div>
    ));
    flush(); expect(idxMounts).toEqual([0]);
    idxList.set(['ok', 'partial', 'boom']); expect(() => flush()).toThrow('idx-boom');
    expect([idxCleanups, idxMounts]).toEqual([[2, 1], [0]]);
    idxList.set(['ok', 'good']); flush();
    expect([v3.container.textContent, idxMounts]).toEqual(['okgood', [0, 1]]);
  });

  it('disposes all doomed rows when For/Index cleanups throw (clear, truncate, middle, shrink) and preserves earlier error priority', () => {
    const cleaned: string[] = [];
    let failOn = 'a';
    const items = signal(['a', 'b', 'c']);
    const v1 = env.mount(() => (
      <div>
        <For each={items.get()} key={(x) => x}>
          {(item) => {
            const v = item();
            onCleanup(() => {
              cleaned.push(v);
              if (v === failOn) { failOn = ''; throw new Error(`boom:${v}`); }
            });
            return <span>{v}</span>;
          }}
        </For>
      </div>
    ));
    flush();
    // Clear, truncate, middle removal, and middle reconcile compaction.
    items.set([]); expect(() => flush()).toThrow('boom:a');
    expect([cleaned, v1.container.textContent]).toEqual([['a', 'b', 'c'], '']);
    items.set(['x', 'y', 'z']); flush(); cleaned.length = 0; failOn = 'y';
    items.set(['x']); expect(() => flush()).toThrow('boom:y');
    expect([cleaned, v1.container.textContent]).toEqual([['y', 'z'], 'x']);
    items.set(['x', 'm', 'n', 'w']); flush(); cleaned.length = 0; failOn = 'm';
    items.set(['x', 'w']); expect(() => flush()).toThrow('boom:m');
    expect([cleaned, v1.container.textContent]).toEqual([['m', 'n'], 'xw']);
    failOn = 'x';
    items.set(['w', 'p', 'q']); expect(() => flush()).toThrow('boom:x');
    items.set(['w', 'z']); flush(); expect(v1.container.textContent).toBe('wz');

    // Index shrink throwing cleanup disposes remaining rows and reconciles DOM.
    const idxCleaned: number[] = [];
    let failIdx = 1;
    const idxItems = signal(['a', 'b', 'c', 'd']);
    const v2 = env.mount(() => (
      <div>
        <Index each={idxItems.get()}>
          {(item, i) => {
            onCleanup(() => {
              idxCleaned.push(i);
              if (i === failIdx) { failIdx = -1; throw new Error(`idx-cleanup:${i}`); }
            });
            return <span>{item()}</span>;
          }}
        </Index>
      </div>
    ));
    flush();
    idxItems.set(['a']); expect(() => flush()).toThrow('idx-cleanup:1');
    expect([idxCleaned, v2.container.textContent]).toEqual([[1, 2, 3], 'a']);
    idxItems.set(['a', 'e']); flush(); expect(v2.container.textContent).toBe('ae');

    // Earlier list cleanup error is not masked by a later user effect error.
    const prio = signal(['a', 'b']);
    let failRow = true;
    const v3 = env.mount(() => {
      effect(() => { if (prio.get().length === 1) throw new Error('later-effect-boom'); });
      return (
        <div>
          <For each={prio.get()} key={(x) => x}>
            {(item) => {
              const v = item();
              onCleanup(() => { if (v === 'b' && failRow) { failRow = false; throw new Error('earlier-cleanup-boom'); } });
              return <span>{v}</span>;
            }}
          </For>
        </div>
      );
    });
    flush();
    prio.set(['a']);
    expect(() => flush()).toThrow('earlier-cleanup-boom');
    expect(v3.container.textContent).toBe('a');
  });

  it('keeps a running single-node outro intact across consecutive text and element updates until done()', () => {
    const mode = signal<'outro' | 'text1' | 'text2' | 'elem1' | 'elem2'>('outro');
    let finishOutro: (() => void) | undefined;
    const leaveSpy = vi.fn((done: () => void) => { finishOutro = done; });
    const host = document.createElement('div');
    env.root(() => {
      insert(host, () => {
        const m = mode.get();
        if (m === 'outro') {
          const el = Object.assign(document.createElement('p'), { textContent: 'leaving' });
          setLeave(el, leaveSpy);
          return el;
        }
        if (m === 'text1') return 'first';
        if (m === 'text2') return 'second';
        return Object.assign(document.createElement(m === 'elem1' ? 'em' : 'strong'), { textContent: m === 'elem1' ? 'first-el' : 'second-el' });
      });
    });
    flush();

    mode.set('text1'); flush();
    expect([leaveSpy.mock.calls.length, host.querySelector('p') !== null, host.textContent]).toEqual([1, true, expect.stringContaining('first')]);
    mode.set('text2'); flush();
    expect(host.querySelector('p')).not.toBeNull();
    expect(host.textContent).toContain('second');
    expect(host.textContent).not.toContain('first');
    finishOutro!();
    expect([host.querySelector('p'), host.textContent]).toEqual([null, 'second']);

    finishOutro = undefined;
    mode.set('outro'); flush();
    mode.set('elem1'); flush();
    expect([leaveSpy.mock.calls.length, host.querySelector('em')?.textContent, host.querySelector('p') !== null]).toEqual([2, 'first-el', true]);
    mode.set('elem2'); flush();
    expect([host.querySelector('p') !== null, host.querySelector('em'), host.querySelector('strong')?.textContent]).toEqual([true, null, 'second-el']);
    finishOutro!();
    expect([host.querySelector('p'), host.innerHTML]).toEqual([null, '<strong>second-el</strong>']);
  });
});

describe('action, spread, transition, deep & unmount hardening', () => {
  it('skips spurious use:action update, avoids className rewrite on spread, cleans dropped class:/booleans, and hardens deep()', () => {
    const count = signal(0), updates: unknown[] = [];
    const el = document.createElement('div');
    env.root(() => use(el, (_n, init: string | null) => (expect(init).toBeNull(), { update: (v: string | null) => void updates.push(v) }), () => (count.get() >= 2 ? 'capped' : null)));
    flush();
    count.set(1); flush(); expect(updates).toEqual([]);
    count.set(2); flush(); expect(updates).toEqual(['capped']);

    // spread with class: directives does not rewrite className on unrelated prop or directive-only updates.
    const title = signal('a'), active = signal(true), sEl = document.createElement('div');
    const writes = env.spyPropWrites(sEl, 'className', Element.prototype);
    env.root(() => spread(sEl, () => ({ class: 'base', title: title.get() }), 'fw-test', () => ({ on: active.get() })));
    flush();
    expect(sEl.className).toBe('base fw-test on');
    const initial = writes.length;
    title.set('b'); flush(); expect([sEl.getAttribute('title'), writes.length]).toEqual(['b', initial]);
    active.set(false); flush(); expect([sEl.classList.contains('on'), writes.length]).toEqual([false, initial]);

    // spread cleans dropped class: keys (keeping base) and resets removed booleans.
    const input = Object.assign(document.createElement('input'), { type: 'checkbox' });
    const propsSig = signal<Record<string, unknown>>({ class: 'base active', indeterminate: true, disabled: true });
    const dirsSig = signal<Record<string, unknown> | undefined>({ active: true, extra: true });
    env.root(() => spread(input, () => propsSig.get(), 'fw-s', () => dirsSig.get()));
    flush();
    expect([input.indeterminate, input.disabled, input.classList.contains('active'), input.classList.contains('extra')]).toEqual([true, true, true, true]);
    dirsSig.set({}); propsSig.set({ class: 'base active' }); flush();
    expect([input.indeterminate, input.disabled, input.classList.contains('extra'), input.classList.contains('active'), input.classList.contains('fw-s')]).toEqual([false, false, false, true, true]);

    const bare = document.createElement('div'), bareDirs = signal<Record<string, unknown> | undefined>({ active: true });
    env.root(() => spread(bare, () => ({}), undefined, () => bareDirs.get()));
    flush(); expect(bare.classList.contains('active')).toBe(true);
    bareDirs.set(undefined); flush();
    expect([bare.classList.contains('active'), bare.hasAttribute('class')]).toEqual([false, false]);

    // deep() ignores deleting inherited properties and notifies truncated indices on string length.
    const obj = deep<{ a: number }>({ a: 1 });
    let objRuns = 0;
    env.root(() => effect(() => { Object.keys(obj); objRuns++; }));
    flush();
    Reflect.deleteProperty(obj, 'toString'); flush();
    expect(objRuns).toBe(1);

    const arr = deep(['x', 'y', 'z']);
    const seenSecond = env.watch(() => arr[1]);
    (arr as unknown as { length: unknown }).length = '1'; flush();
    expect(seenSecond).toEqual(['y', undefined]);
  });

  it('handles transition CSS colons, stale onfinish, unmount outro cancellation, and intro->outro handoff', async () => {
    const mountShow = (el: HTMLElement, flags: number, cfg: { delay?: number; duration?: number; css: (t: number) => string; tick?: (t: number) => void }, initial = false) => {
      const show = signal(initial);
      const root = document.createElement('div');
      const unmount = env.defer(
        rawRender(() => <Show when={show.get()}>{() => (transition(el, () => cfg, undefined, flags), el)}</Show>, root),
      );
      flush();
      return { show, root, unmount };
    };

    // 1. CSS values with colons & idempotent onfinish.
    const el1 = document.createElement('div');
    const anims1 = env.stubAnimate(el1);
    const onIntroEnd = vi.fn();
    el1.addEventListener('introend', onIntroEnd);
    const s1 = mountShow(el1, 1, { delay: 10, duration: 16, css: () => '; background-image: url(https://example.com/a.png); opacity: 0.5;' });
    s1.show.set(true); flush(); await Promise.resolve();
    anims1[0]!.onfinish!();
    expect(anims1[1]!.keyframes[0]).toEqual({ backgroundImage: 'url(https://example.com/a.png)', opacity: '0.5' });
    anims1[1]!.onfinish!(); anims1[1]!.onfinish!();
    expect(onIntroEnd).toHaveBeenCalledTimes(1);

    // 2. Pending $$leave cleared on render() unmount.
    const cLeave = document.createElement('div');
    const uLeave = rawRender(() => { const d = document.createElement('div'); setLeave(d, () => {}); return d; }, cLeave);
    const leavingEl = cLeave.querySelector('div') as HTMLDivElement & { $$leave?: unknown };
    expect(leavingEl.$$leave).toBeDefined();
    uLeave();
    expect([leavingEl.$$leave, cLeave.childNodes.length]).toEqual([undefined, 0]);

    // 3. Root unmount cancels started outro so reused DOM node stays in root2.
    const elReuse = Object.assign(document.createElement('div'), { textContent: 'reusable' });
    const animsR = env.stubAnimate(elReuse);
    const sR = mountShow(elReuse, 2, { duration: 120, css: (t) => `opacity: ${t}` }, true);
    sR.show.set(false); flush(); await Promise.resolve();
    animsR[0]!.onfinish!();
    const outroFinish = animsR[1]!.onfinish!;
    expect(elReuse.inert).toBe(true);
    sR.unmount();
    expect(animsR[1]!.cancel).toHaveBeenCalled();
    expect(elReuse.inert).toBe(false);
    const root2 = document.createElement('div');
    const u2 = env.defer(rawRender(() => elReuse, root2));
    outroFinish();
    expect(elReuse.parentNode).toBe(root2);
    u2();

    // 4. Intro-only & bidirectional unmounted before microtask never start; already-started bidirectional aborts on unmount.
    for (const flags of [1, 3]) {
      const el = document.createElement('div'), anims = env.stubAnimate(el), tick = vi.fn(), onEnd = vi.fn();
      el.addEventListener('introend', onEnd);
      const s = mountShow(el, flags, { duration: 100, css: (t) => `opacity: ${t}`, tick });
      s.show.set(true); flush(); s.unmount(); await Promise.resolve();
      expect([anims.length, tick.mock.calls.length, onEnd.mock.calls.length]).toEqual([0, 0, 0]);
    }
    const elB = document.createElement('div'), animsB = env.stubAnimate(elB);
    const sB = mountShow(elB, 3, { duration: 100, css: (t) => `opacity: ${t}` });
    sB.show.set(true); flush(); await Promise.resolve();
    expect(animsB).toHaveLength(1);
    sB.unmount(); await Promise.resolve();
    expect(animsB[0]!.cancel).toHaveBeenCalled();

    // 5. Local intro->outro handoff preserves progress, cancels intro, and removes node on finish.
    const elH = document.createElement('div'), animsH = env.stubAnimate(elH);
    const sH = mountShow(elH, 3, { duration: 100, css: (t) => `opacity: ${t}` });
    sH.show.set(true); flush(); await Promise.resolve();
    animsH[0]!.onfinish!();
    animsH[1]!.currentTime = 50;
    sH.show.set(false); flush();
    expect(elH.parentNode).toBe(sH.root);
    await Promise.resolve();
    animsH[2]!.onfinish!();
    expect(animsH[1]!.cancel).toHaveBeenCalled();
    expect(animsH[3]!.opts?.duration).toBe(50);
    animsH[3]!.onfinish!();
    expect(elH.parentNode).toBeNull();
  });
});
