// @vitest-environment happy-dom
// Bindings (`bind:`, `ref`, `use:`, `onWindow`) and transitions (`fade`, `fly`, local intros/outros, handoff & cancellation).
import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import { describe, expect, it, vi } from 'vitest';
import { bindable, defaults, effect, fade, flush, fly, For, Key, onWindow, Show, signal, splitProps, type Action, type Signal } from 'fw';
import { bindValue, use } from './attrs';
import { render as rawRender, setLeave } from './dom';
import { transition } from './motion';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('bind:, ref, use:, props & window listeners', () => {
  it('handles bind:value (skipping equivalent writes), bind:checked, bind:group, select, ref, defaults, bindable, use:, and onWindow', () => {
    const text = signal('a'), n = signal<number | null>(3);
    const [t, num] = [...env.mount(() => <div><input bind:value={text} /><input type="number" bind:value={n} /></div>).container.querySelectorAll('input')];
    expect(t!.value).toBe('a');
    t!.value = 'abc'; t!.dispatchEvent(new Event('input', { bubbles: true })); expect(text.get()).toBe('abc');
    text.set('x'); flush(); expect(t!.value).toBe('x');
    num!.value = '7'; num!.dispatchEvent(new Event('input', { bubbles: true })); expect(n.get()).toBe(7);

    const val = signal<unknown>(42), input = Object.assign(document.createElement('input'), { type: 'text', value: '42' });
    const writes = env.spyPropWrites(input, 'value', HTMLInputElement.prototype);
    env.mount(() => (bindValue(input, val), input));
    flush(); expect(writes).toHaveLength(0);
    val.set(null); flush(); expect([input.value, writes.length]).toEqual(['', 1]);
    val.set(undefined); flush(); expect(writes).toHaveLength(1);

    const on = signal(false), pick = signal('b'), many = signal<string[]>(['x']), selVal = signal('two'), elRef = signal<HTMLElement>(), show = signal(true);
    let fnRef: HTMLElement | undefined;
    const { container } = env.mount(() => (
      <div ref={(e) => (fnRef = e)}>
        <input type="checkbox" bind:checked={on} />
        <input type="radio" value="a" bind:group={pick} />
        <input type="radio" value="b" bind:group={pick} />
        <input type="checkbox" value="x" bind:group={many} />
        <input type="checkbox" value="y" bind:group={many} />
        <select bind:value={selVal}><For each={['one', 'two', 'three']}>{(o) => <option value={o()}>{o()}</option>}</For></select>
        <Show when={show.get()}><span ref={elRef} /></Show>
      </div>
    ));
    flush();
    const inputs = [...container.querySelectorAll('input')];
    inputs[0]!.click(); expect([on.get(), inputs[2]!.checked]).toEqual([true, true]);
    inputs[1]!.click(); expect(pick.get()).toBe('a');
    inputs[4]!.click(); expect(many.get()).toEqual(['x', 'y']);
    many.set([]); flush(); expect(inputs[3]!.checked).toBe(false);
    const sel = container.querySelector('select')!; expect(sel.value).toBe('two');
    sel.value = 'three'; sel.dispatchEvent(new Event('change', { bubbles: true })); expect(selVal.get()).toBe('three');
    expect([fnRef?.tagName, elRef.get()?.tagName]).toEqual(['DIV', 'SPAN']);
    show.set(false); flush(); expect(elRef.get()).toBeUndefined();

    // defaults, bindable (bound/unbound), reactive rest spreads.
    const size = signal<string | undefined>(undefined), seen: string[] = [];
    const DefC = (props: { size?: string }) => { const p = defaults(props, { size: 'md' }); effect(() => void seen.push(p.size)); return null; };
    env.mount(() => <DefC size={size.get()} />);
    flush(); size.set('lg'); flush(); size.set(undefined); flush(); expect(seen).toEqual(['md', 'lg', 'md']);

    const parent = signal(1);
    let inner!: Signal<number>;
    const BindC = (props: { value?: number }) => ((inner = bindable(props, 'value', 0)), null);
    const a = env.mount(() => <BindC bind:value={parent} />); inner.set(5); expect(parent.get()).toBe(5); a.unmount();
    env.mount(() => <BindC value={parent.get()} />); inner.set(9); expect([inner.get(), parent.get()]).toEqual([9, 5]);
    parent.set(6); expect(inner.get()).toBe(6);

    const title = signal('a'), Inner = (props: { title?: string }) => <i title={props.title} />;
    const Outer = (props: { label: string; title?: string }) => { const [, rest] = splitProps(props, ['label']); return <div {...rest}><Inner {...rest} /></div>; };
    const rRest = env.mount(() => <Outer label="x" title={title.get()} />);
    title.set('b'); flush();
    expect([rRest.container.querySelector('div')!.title, rRest.container.querySelector('i')!.title, rRest.container.querySelector('div')!.hasAttribute('label')]).toEqual(['b', 'b', false]);

    // use: actions (updates, destroy, skip spurious equal update, list form) & onWindow cleanup.
    const log: string[] = [];
    const action: Action<HTMLElement, string> = (node, p) => (log.push(`init ${p} ${node.isConnected}`), { update: (q) => log.push(`update ${q}`), destroy: () => log.push('destroy') });
    const p = signal('a'), showAct = signal(true);
    env.mount(() => <Show when={showAct.get()}>{() => <b use:action={p.get()} />}</Show>);
    expect(log).toEqual([]); flush(); expect(log).toEqual(['init a true']);
    p.set('b'); flush(); showAct.set(false); flush(); expect(log).toEqual(['init a true', 'update b', 'destroy']);

    const count = signal(0), updates: unknown[] = [], actEl = document.createElement('div');
    env.root(() => use(actEl, (_n, init: string | null) => (expect(init).toBeNull(), { update: (v: string | null) => void updates.push(v) }), () => (count.get() >= 2 ? 'capped' : null)));
    flush(); count.set(1); flush(); expect(updates).toEqual([]);
    count.set(2); flush(); expect(updates).toEqual(['capped']);

    const uSeen: string[] = [];
    const actA: Action<HTMLElement, string> = (_, v) => void uSeen.push(`a ${v}`), actB: Action<HTMLElement> = () => void uSeen.push('b');
    env.mount(() => <div><i use={[actA, 'x']} /><i use={[[actA, 'y'], actB]} /></div>);
    flush(); expect(uSeen).toEqual(['a x', 'a y', 'b']);

    const winFn = vi.fn(), WinC = () => (onWindow('keydown', winFn), null);
    const w = env.mount(() => <WinC />);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); w.unmount();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); expect(winFn).toHaveBeenCalledOnce();
  });

  it('bind:clientWidth does not retain unmounted elements and continues serving subsequent ones', async () => {
    setFlagsFromString('--expose-gc');
    const gc = runInNewContext('gc') as () => void;
    let notify: ResizeObserverCallback | undefined;
    class FakeObserver { constructor(cb: ResizeObserverCallback) { notify ??= cb; } observe() {} unobserve() {} disconnect() {} }
    vi.stubGlobal('ResizeObserver', FakeObserver);
    env.defer(() => vi.unstubAllGlobals());

    const width = signal(0), first = env.mount(() => <div class="first" bind:clientWidth={width} />);
    flush();
    const gone = new WeakRef(first.container.firstElementChild!);
    first.unmount();

    const w2 = signal(0), second = env.mount(() => <div class="second" bind:clientWidth={w2} />);
    flush();
    const el = second.container.querySelector('.second')!;
    Object.defineProperty(el, 'clientWidth', { value: 321 });
    notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver);
    expect(w2.get()).toBe(321);
    second.unmount();
    await new Promise((r) => setTimeout(r, 0));
    gc();
    expect(gone.deref()).toBeUndefined();
  });
});

describe('transitions', () => {
  it('runs local For/Key intros & outros, matches Svelte fade/fly CSS, and handles CSS colons, cancellation, and intro->outro handoff', async () => {
    const list = signal([1, 2]), ends: string[] = [];
    const slow = (node: Element) => {
      node.addEventListener('outroend', () => ends.push('out'));
      node.addEventListener('introend', () => ends.push('in'));
      return { duration: 10, css: (t: number) => `opacity: ${t}` };
    };
    const { container } = env.mount(() => <ul><For each={list.get()}>{(n) => <li transition:slow={{}}>{n()}</li>}</For></ul>);
    flush(); await new Promise((r) => setTimeout(r, 80)); expect(ends).toEqual([]);
    list.set([1, 2, 3]); flush(); await vi.waitFor(() => expect(ends).toEqual(['in']), { timeout: 3000, interval: 10 });
    list.set([1, 3]); flush(); expect(container.querySelectorAll('li')).toHaveLength(3);
    await vi.waitFor(() => expect(ends).toEqual(['in', 'out']), { timeout: 3000, interval: 10 });
    expect(container.textContent).toBe('13');

    const k = signal(1), keyEnds: number[] = [];
    const t = (node: Element) => (node.addEventListener('introend', () => keyEnds.push(k.peek())), { duration: 10, css: (x: number) => `opacity: ${x}` });
    env.mount(() => <Key when={k.get()}><div in:t={{}}>{k.get()}</div></Key>);
    flush(); await new Promise((r) => setTimeout(r, 60)); expect(keyEnds).toEqual([]);
    k.set(2); flush(); await vi.waitFor(() => expect(keyEnds).toEqual([2]), { timeout: 3000, interval: 10 });

    const elCss = env.bodyDiv(); elCss.style.opacity = '1';
    expect(fade(elCss, { duration: 160 }).css!(0.5, 0.5)).toBe('opacity: 0.5');
    const f = fly(elCss, { y: 8 });
    expect([f.css!(0.5, 0.5).replace(/\s+/g, ' ').trim(), f.duration]).toEqual(['transform: translate(0px, 4px); opacity: 0.5', 400]);

    const mountShow = (el: HTMLElement, flags: number, cfg: { delay?: number; duration?: number; css: (t: number) => string; tick?: (t: number) => void }, initial = false) => {
      const show = signal(initial), root = document.createElement('div');
      const unmount = env.defer(rawRender(() => <Show when={show.get()}>{() => (transition(el, () => cfg, undefined, flags), el)}</Show>, root));
      flush();
      return { show, root, unmount };
    };

    const el1 = document.createElement('div'), anims1 = env.stubAnimate(el1), onIntroEnd = vi.fn();
    el1.addEventListener('introend', onIntroEnd);
    const s1 = mountShow(el1, 1, { delay: 10, duration: 16, css: () => '; background-image: url(https://example.com/a.png); opacity: 0.5;' });
    s1.show.set(true); flush(); await Promise.resolve();
    anims1[0]!.onfinish!();
    expect(anims1[1]!.keyframes[0]).toEqual({ backgroundImage: 'url(https://example.com/a.png)', opacity: '0.5' });
    anims1[1]!.onfinish!(); anims1[1]!.onfinish!(); expect(onIntroEnd).toHaveBeenCalledTimes(1);

    const cLeave = document.createElement('div');
    const uLeave = rawRender(() => { const d = document.createElement('div'); setLeave(d, () => {}); return d; }, cLeave);
    const leavingEl = cLeave.querySelector('div') as HTMLDivElement & { $$leave?: unknown };
    expect(leavingEl.$$leave).toBeDefined();
    uLeave(); expect([leavingEl.$$leave, cLeave.childNodes.length]).toEqual([undefined, 0]);

    const elReuse = Object.assign(document.createElement('div'), { textContent: 'reusable' }), animsR = env.stubAnimate(elReuse);
    const sR = mountShow(elReuse, 2, { duration: 120, css: (x) => `opacity: ${x}` }, true);
    sR.show.set(false); flush(); await Promise.resolve(); animsR[0]!.onfinish!();
    const outroFinish = animsR[1]!.onfinish!;
    expect(elReuse.inert).toBe(true);
    sR.unmount(); expect(animsR[1]!.cancel).toHaveBeenCalled(); expect(elReuse.inert).toBe(false);
    const root2 = document.createElement('div'), u2 = env.defer(rawRender(() => elReuse, root2));
    outroFinish(); expect(elReuse.parentNode).toBe(root2); u2();

    for (const flags of [1, 3]) {
      const el = document.createElement('div'), anims = env.stubAnimate(el), tickFn = vi.fn(), onEnd = vi.fn();
      el.addEventListener('introend', onEnd);
      const s = mountShow(el, flags, { duration: 100, css: (x) => `opacity: ${x}`, tick: tickFn });
      s.show.set(true); flush(); s.unmount(); await Promise.resolve();
      expect([anims.length, tickFn.mock.calls.length, onEnd.mock.calls.length]).toEqual([0, 0, 0]);
    }
    const elB = document.createElement('div'), animsB = env.stubAnimate(elB);
    const sB = mountShow(elB, 3, { duration: 100, css: (x) => `opacity: ${x}` });
    sB.show.set(true); flush(); await Promise.resolve(); expect(animsB).toHaveLength(1);
    sB.unmount(); await Promise.resolve(); expect(animsB[0]!.cancel).toHaveBeenCalled();

    const elH = document.createElement('div'), animsH = env.stubAnimate(elH);
    const sH = mountShow(elH, 3, { duration: 100, css: (x) => `opacity: ${x}` });
    sH.show.set(true); flush(); await Promise.resolve();
    animsH[0]!.onfinish!(); animsH[1]!.currentTime = 50;
    sH.show.set(false); flush(); expect(elH.parentNode).toBe(sH.root);
    await Promise.resolve(); animsH[2]!.onfinish!();
    expect(animsH[1]!.cancel).toHaveBeenCalled(); expect(animsH[3]!.opts?.duration).toBe(50);
    animsH[3]!.onfinish!(); expect(elH.parentNode).toBeNull();
  });
});
