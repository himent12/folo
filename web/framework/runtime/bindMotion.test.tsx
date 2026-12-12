// @vitest-environment happy-dom
// Bindings (`bind:`, `ref`, `use:`, `onWindow`) and transitions (`fade`, `fly`, local intros/outros, handoff & cancellation).
import { describe, expect, it, vi } from 'vitest';
import { bindable, defaults, effect, fade, flush, fly, For, Key, onWindow, Show, signal, splitProps, type Action, type Signal } from 'fw';
import { bindValue, use } from './attrs';
import { render as rawRender, setLeave } from './dom';
import { transition } from './motion';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('bind:, ref, use:, props & window listeners', () => {
  it('handles bind:value/checked/group/clientWidth, select, ref, defaults, bindable, use:, and onWindow', () => {
    const text = signal('a'), n = signal<number | null>(3), on = signal(false), pick = signal('b'), many = signal<string[]>(['x']), selVal = signal('two'), elRef = signal<HTMLElement>(), show = signal(true);
    let fnRef: HTMLElement | undefined;
    const { container } = env.mount(() => (
      <div ref={(e) => (fnRef = e)}>
        <input bind:value={text} /><input type="number" bind:value={n} />
        <input type="checkbox" bind:checked={on} />
        <input type="radio" value="a" bind:group={pick} /><input type="radio" value="b" bind:group={pick} />
        <input type="checkbox" value="x" bind:group={many} /><input type="checkbox" value="y" bind:group={many} />
        <select bind:value={selVal}><For each={['one', 'two', 'three']}>{(o) => <option value={o()}>{o()}</option>}</For></select>
        <Show when={show.get()}><span ref={elRef} /></Show>
      </div>
    ));
    flush();
    const inputs = [...container.querySelectorAll('input')];
    inputs[0]!.value = 'abc'; inputs[0]!.dispatchEvent(new Event('input', { bubbles: true }));
    inputs[1]!.value = '7'; inputs[1]!.dispatchEvent(new Event('input', { bubbles: true }));
    inputs[2]!.click(); inputs[3]!.click(); inputs[6]!.click();
    expect([text.get(), n.get(), on.get(), pick.get(), many.get()]).toEqual(['abc', 7, true, 'a', ['x', 'y']]);
    text.set('x'); many.set([]); flush();
    expect([inputs[0]!.value, inputs[5]!.checked]).toEqual(['x', false]);
    const sel = container.querySelector('select')!; sel.value = 'three'; sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect([selVal.get(), fnRef?.tagName, elRef.get()?.tagName]).toEqual(['three', 'DIV', 'SPAN']);
    show.set(false); flush(); expect(elRef.get()).toBeUndefined();

    const val = signal<unknown>(42), inp = Object.assign(document.createElement('input'), { type: 'text', value: '42' });
    const writes = env.spyPropWrites(inp, 'value', HTMLInputElement.prototype);
    env.mount(() => (bindValue(inp, val), inp)); flush(); expect(writes).toHaveLength(0);
    val.set(null); flush(); val.set(undefined); flush(); expect([inp.value, writes.length]).toEqual(['', 1]);

    // defaults, bindable, reactive rest spread, use:, onWindow, and ResizeObserver bind:clientWidth.
    const size = signal<string | undefined>(undefined), seen: string[] = [];
    const DefC = (props: { size?: string }) => { const p = defaults(props, { size: 'md' }); effect(() => void seen.push(p.size)); return null; };
    env.mount(() => <DefC size={size.get()} />); flush(); size.set('lg'); flush(); size.set(undefined); flush();
    expect(seen).toEqual(['md', 'lg', 'md']);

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

    const log: string[] = [], p = signal('a'), showAct = signal(true);
    const action: Action<HTMLElement, string> = (node, v) => (log.push(`init ${v} ${node.isConnected}`), { update: (q) => log.push(`update ${q}`), destroy: () => log.push('destroy') });
    env.mount(() => <Show when={showAct.get()}>{() => <b use:action={p.get()} />}</Show>);
    flush(); p.set('b'); flush(); showAct.set(false); flush();
    expect(log).toEqual(['init a true', 'update b', 'destroy']);

    const updates: unknown[] = [], count = signal(0), listLog: string[] = [];
    env.root(() => use(document.createElement('div'), (_n, init: string | null) => (expect(init).toBeNull(), { update: (v: string | null) => void updates.push(v) }), () => (count.get() >= 2 ? 'capped' : null)));
    flush(); count.set(1); flush(); count.set(2); flush(); expect(updates).toEqual(['capped']);
    const actA: Action<HTMLElement, string> = (_n, v) => (listLog.push(`A:${v}`), { destroy: () => listLog.push('A:end') });
    const actB: Action<HTMLElement, undefined> = () => (listLog.push('B'), { destroy: () => listLog.push('B:end') });
    const u1 = env.mount(() => <div use={[actA, 'x']} />), u2 = env.mount(() => <div use={[[actA, 'y'], actB]} />);
    flush(); u1.unmount(); u2.unmount();
    expect(listLog).toEqual(['A:x', 'A:y', 'B', 'A:end', 'A:end', 'B:end']);

    const winFn = vi.fn(), w = env.mount(() => (onWindow('keydown', winFn), null));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); w.unmount();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); expect(winFn).toHaveBeenCalledOnce();

    let notify: ResizeObserverCallback | undefined;
    const observed = new Set<Element>();
    vi.stubGlobal('ResizeObserver', class {
      constructor(cb: ResizeObserverCallback) { notify ??= cb; }
      observe(el: Element) { observed.add(el); }
      unobserve(el: Element) { observed.delete(el); }
      disconnect() { observed.clear(); }
    });
    env.defer(() => vi.unstubAllGlobals());
    const width = signal(0), ro = env.mount(() => <div class="sz" bind:clientWidth={width} />); flush();
    const el = ro.container.querySelector('.sz')!; Object.defineProperty(el, 'clientWidth', { configurable: true, value: 321 });
    notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver);
    expect([width.get(), observed.has(el)]).toEqual([321, true]);
    ro.unmount();
    expect(observed.has(el)).toBe(false);
    Object.defineProperty(el, 'clientWidth', { configurable: true, value: 999 });
    notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver);
    expect(width.get()).toBe(321);
    const width2 = signal(0), ro2 = env.mount(() => <div class="sz2" bind:clientWidth={width2} />); flush();
    const el2 = ro2.container.querySelector('.sz2')!; Object.defineProperty(el2, 'clientWidth', { value: 222 });
    notify!([{ target: el2 } as ResizeObserverEntry], {} as ResizeObserver);
    expect(width2.get()).toBe(222);
  });
});

describe('transitions', () => {
  it('runs local For/Key intros & outros, matches fade/fly CSS, and handles cancellation & intro->outro handoff', async () => {
    const list = signal([1, 2]), ends: string[] = [];
    const slow = (node: Element) => {
      node.addEventListener('outroend', () => ends.push('out'));
      node.addEventListener('introend', () => ends.push('in'));
      return { duration: 10, css: (t: number) => `opacity: ${t}` };
    };
    const { container } = env.mount(() => <ul><For each={list.get()}>{(n) => <li transition:slow={{}}>{n()}</li>}</For></ul>);
    flush(); list.set([1, 2, 3]); flush(); await vi.waitFor(() => expect(ends).toEqual(['in']), { timeout: 3000, interval: 10 });
    list.set([1, 3]); flush(); expect(container.querySelectorAll('li')).toHaveLength(3);
    await vi.waitFor(() => expect(ends).toEqual(['in', 'out']), { timeout: 3000, interval: 10 });
    expect(container.textContent).toBe('13');

    const k = signal(1), keyEnds: number[] = [];
    const kt = (node: Element) => (node.addEventListener('introend', () => keyEnds.push(k.peek())), { duration: 10, css: (x: number) => `opacity: ${x}` });
    env.mount(() => <Key when={k.get()}><div in:kt={{}}>{k.get()}</div></Key>);
    flush(); k.set(2); flush(); await vi.waitFor(() => expect(keyEnds).toEqual([2]), { timeout: 3000, interval: 10 });

    const elCss = env.bodyDiv(); elCss.style.opacity = '1';
    expect(fade(elCss, { duration: 160 }).css!(0.5, 0.5)).toBe('opacity: 0.5');
    const f = fly(elCss, { y: 8 });
    expect([f.css!(0.5, 0.5).replace(/\s+/g, ' ').trim(), f.duration]).toEqual(['transform: translate(0px, 4px); opacity: 0.5', 400]);

    const mountShow = (el: HTMLElement, flags: number, cfg: { delay?: number; duration?: number; css: (t: number) => string }, initial = false) => {
      const show = signal(initial), root = document.createElement('div');
      const unmount = env.defer(rawRender(() => <Show when={show.get()}>{() => (transition(el, () => cfg, undefined, flags), el)}</Show>, root));
      flush(); return { show, root, unmount };
    };

    const el1 = document.createElement('div'), anims1 = env.stubAnimate(el1), onIntroEnd = vi.fn();
    el1.addEventListener('introend', onIntroEnd);
    const s1 = mountShow(el1, 1, { delay: 10, duration: 16, css: () => '; background-image: url(https://example.com/a.png); opacity: 0.5;' });
    s1.show.set(true); flush(); await Promise.resolve(); anims1[0]!.onfinish!();
    expect(anims1[1]!.keyframes[0]).toEqual({ backgroundImage: 'url(https://example.com/a.png)', opacity: '0.5' });
    anims1[1]!.onfinish!(); anims1[1]!.onfinish!(); expect(onIntroEnd).toHaveBeenCalledTimes(1);

    const elReuse = Object.assign(document.createElement('div'), { textContent: 'reusable' }), animsR = env.stubAnimate(elReuse);
    const sR = mountShow(elReuse, 2, { duration: 120, css: (x) => `opacity: ${x}` }, true);
    sR.show.set(false); flush(); await Promise.resolve(); animsR[0]!.onfinish!();
    expect(elReuse.inert).toBe(true);
    const otherRoot = document.createElement('div');
    sR.unmount(); otherRoot.appendChild(elReuse); animsR[1]!.onfinish!();
    expect([animsR[1]!.cancel.mock.calls.length, elReuse.inert, elReuse.parentNode === otherRoot]).toEqual([1, false, true]);

    const elPre = document.createElement('div'), animsPre = env.stubAnimate(elPre), preEnd = vi.fn();
    elPre.addEventListener('introend', preEnd);
    const sPre = mountShow(elPre, 1, { duration: 40, css: (x) => `opacity: ${x}` });
    sPre.show.set(true); flush(); sPre.unmount(); await Promise.resolve();
    expect([animsPre.length, preEnd.mock.calls.length]).toEqual([0, 0]);

    const elH = document.createElement('div'), animsH = env.stubAnimate(elH);
    const sH = mountShow(elH, 3, { duration: 100, css: (x) => `opacity: ${x}` });
    sH.show.set(true); flush(); await Promise.resolve(); animsH[0]!.onfinish!(); animsH[1]!.currentTime = 50;
    sH.show.set(false); flush(); await Promise.resolve(); animsH[2]!.onfinish!();
    expect([animsH[1]!.cancel.mock.calls.length, animsH[3]!.opts?.duration]).toEqual([1, 50]);
    animsH[3]!.onfinish!(); expect(elH.parentNode).toBeNull();

    const cLeave = document.createElement('div');
    const uLeave = rawRender(() => { const d = document.createElement('div'); setLeave(d, () => {}); return d; }, cLeave);
    uLeave(); expect(cLeave.childNodes).toHaveLength(0);
  });
});
