// @vitest-environment happy-dom
// Component semantics (`propJsx`, porting regressions, `createIcon`), bindings (`bind:`, `ref`, `use:`, `onWindow`), and transitions (`fade`, `fly`).
import { describe, expect, it, vi } from 'vitest';
import { bindable, computed, createContext, createUniqueId, deep, defaults, Dynamic, effect, fade, flush, fly, For, getOwner, Key, mergeProps, onCleanup, onWindow, Show, signal, splitProps, type Action, type Owner, type Signal } from 'fw';
import { bindValue, use } from './attrs';
import { render as rawRender, setLeave } from './dom';
import { createIcon } from './icon';
import { transition } from './motion';
import { attrs, html, useRuntimeTest } from '../testing';

const env = useRuntimeTest();
function makeTracked(text = 'x') {
  const c = { mounts: 0, destroys: 0 };
  const Comp = () => (c.mounts++, onCleanup(() => c.destroys++), <em>{text}</em>);
  return { Comp, c, tuple: () => [c.mounts, c.destroys] as [number, number], reset: () => ((c.mounts = 0), (c.destroys = 0)) };
}

describe('propJsx, porting regressions & createIcon', () => {
  it('memoizes conditional JSX props, keeps distinct slots/callbacks/context, disposes hidden slots, and recovers on cleanup throw', () => {
    const CTX = createContext('missing');
    let mounts = 0, destroys = 0, ctxSeen = '';
    const act = () => (mounts++, { destroy: () => void destroys++ });
    const Leaf = () => ((ctxSeen = CTX.get()), <em use:act>ok</em>);
    const RowBox = (props: { control?: JSX.Element; extra?: string }) => (CTX.set('from-row'), <section data-extra={props.extra}>{props.control ? <div class="ctl">{props.control}</div> : null}</section>);
    const extra = signal('a'), v1 = env.mount(() => <RowBox {...{ extra: extra.get() }} control={<Leaf />} />);
    flush(); expect([mounts, destroys, ctxSeen, v1.container.querySelector('.ctl em')?.textContent]).toEqual([1, 0, 'from-row', 'ok']);
    v1.unmount(); expect(destroys).toBe(1);

    const t = makeTracked('hi'), open = signal(false);
    const GateBox = (props: { body?: JSX.Element }) => <div>{open.get() ? <div class="body">{props.body}</div> : null}</div>;
    const v2 = env.mount(() => <GateBox body={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([0, 0]);
    open.set(true); flush(); expect(t.tuple()).toEqual([1, 0]);
    open.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    open.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v2.unmount(); expect(t.c.destroys).toBe(2);

    const Dual = (props: { slot?: JSX.Element }) => <>{props.slot ? <><div class="a">{props.slot}</div><div class="b">{props.slot}</div></> : null}</>;
    const d = env.mount(() => <Dual slot={<em>both</em>} />);
    flush(); expect([d.container.querySelector('.a em')?.textContent, d.container.querySelector('.b em')?.textContent]).toEqual(['both', 'both']);

    const show = signal(false), seen: boolean[] = [];
    const cb = (arg: { ok: boolean }) => (seen.push(arg.ok), <span>{arg.ok ? 'yes' : 'no'}</span>);
    const Consumer = (props: { slot: JSX.Element | ((arg: { ok: boolean }) => JSX.Element) }) => <div>{typeof props.slot === 'function' ? props.slot({ ok: true }) : props.slot}</div>;
    const d3 = env.mount(() => <Consumer slot={show.get() ? <em>elem</em> : cb} />);
    flush(); expect([seen, d3.container.textContent]).toEqual([[true], 'yes']);
    show.set(true); flush(); expect(d3.container.querySelector('em')?.textContent).toBe('elem');

    const DCTX = createContext('missing');
    let dCtx = '', dMounts = 0, dDestroys = 0;
    const DLeaf = () => ((dCtx = DCTX.get()), dMounts++, onCleanup(() => dDestroys++), <i>leaf</i>);
    const InnerConsumer = (props: { control?: JSX.Element; label?: string }) => {
      DCTX.set('inner-ctx');
      const p = defaults(props, { label: 'def' }), [local, rest] = splitProps(p, ['label']);
      expect([Reflect.ownKeys(mergeProps(p)).filter((k) => typeof k === 'symbol'), Reflect.ownKeys(rest).filter((k) => typeof k === 'symbol')]).toEqual([[], []]);
      return <section data-label={local.label}>{rest.control ? <div class="ctl">{rest.control}</div> : null}</section>;
    };
    const MidForward = (props: { control?: JSX.Element; tag?: string }) => { DCTX.set('mid-ctx'); const [, rest] = splitProps(props, ['tag']); return <InnerConsumer {...rest} />; };
    const showDyn = signal(true), v3 = env.mount(() => <Dynamic component={showDyn.get() ? MidForward : null} control={<DLeaf />} />);
    flush(); expect([dCtx, dMounts, dDestroys]).toEqual(['inner-ctx', 1, 0]);
    showDyn.set(false); flush(); expect(dDestroys).toBe(1);
    showDyn.set(true); flush(); expect([dMounts, v3.container.querySelector('.ctl i')?.textContent]).toEqual([2, 'leaf']);
    v3.unmount(); expect(dDestroys).toBe(2);

    const t2 = makeTracked('ok'), a = signal(false), showBody = signal(true);
    const ElseIfHost = (props: { body?: JSX.Element }) => <div>{a.get() ? <span>A</span> : props.body ? <b>{props.body}</b> : null}</div>;
    const ve = env.mount(() => <ElseIfHost body={showBody.get() ? <t2.Comp /> : null} />);
    flush(); expect(t2.tuple()).toEqual([1, 0]);
    a.set(true); flush(); expect(t2.tuple()).toEqual([1, 1]);
    a.set(false); flush(); expect(t2.tuple()).toEqual([2, 1]);
    showBody.set(false); flush(); expect(t2.tuple()).toEqual([2, 2]);
    ve.unmount(); t2.reset();
    const RepComputed = (props: { slot: JSX.Element }) => { const both = computed(() => [props.slot, props.slot]); return <div>{both.get()}</div>; };
    const vr = env.mount(() => <RepComputed slot={<t2.Comp />} />);
    flush(); expect([vr.container.querySelectorAll('em').length, t2.tuple()]).toEqual([2, [2, 0]]);
    vr.unmount(); expect(t2.c.destroys).toBe(2);

    for (const chained of [false, true]) {
      env.subcase(() => {
        const o = signal(true); let armed = true;
        const Flaky = () => (onCleanup(() => { if (armed) { armed = false; throw new Error('cleanup boom'); } }), <em>flaky</em>);
        const Host = (props: { slot: JSX.Element }) => { const inner = computed(() => (o.get() ? props.slot : null)); return <div>{(chained ? computed(() => inner.get()) : inner).get()}</div>; };
        const v = env.mount(() => <Host slot={<Flaky />} />);
        flush(); o.set(false); expect(() => flush()).toThrow('cleanup boom');
        o.set(true); expect(() => flush()).not.toThrow(); expect(v.container.querySelector('em')?.textContent).toBe('flaky');
      });
    }
  });

  it('handles porting regressions (conditional order, fragment splits, bindable, select, cssText, effect deferral) and createIcon', async () => {
    let made = 0;
    const Leaf = () => (made++, <b>leaf</b>), Box = (p: { children?: JSX.Element }) => <div>{p.children}</div>, on = signal(false);
    const r1 = env.mount(() => <Box>{on.get() ? <Leaf /> : null}</Box>);
    on.set(true); flush(); expect([made, html(r1.container)]).toEqual([1, '<div><b>leaf</b></div>']);
    on.set(false); flush(); on.set(true); flush(); expect(made).toBe(2);

    const order: string[] = [], ids: string[] = [];
    const A = (p: { n: string; children?: JSX.Element }) => (order.push(p.n), ids.push(createUniqueId()), <i>{p.children}</i>);
    env.mount(() => <A n="page"><A n="cond" /><A n="static" /></A>);
    const num = (id: string) => Number(id.slice(1));
    expect([order, num(ids[1]!), num(ids[2]!)]).toEqual([['page', 'cond', 'static'], num(ids[0]!) + 1, num(ids[0]!) + 2]);

    const a = signal<JSX.Element>('a'), b = signal<JSX.Element>('b'), snipMade: string[] = [];
    const button = () => (snipMade.push('button'), <button>btn</button>), Frag = () => <>start {a.get()} mid {b.get()} end</>;
    const d2 = env.mount(() => <div><Frag /></div>).container.querySelector('div')!;
    a.set(() => button); flush(); const btn = d2.querySelector('button')!; btn.dataset.state = 'pressed';
    b.set(Object.assign(document.createElement('i'), { textContent: 'i' })); flush();
    expect([d2.textContent, btn.dataset.state, snipMade, d2.querySelector('button')]).toEqual(['start btn mid i end', 'pressed', ['button'], btn]);
    b.set('plain'); flush(); expect([d2.querySelector('button'), snipMade]).toEqual([btn, ['button']]);

    const ends: string[] = [], slow = (node: Element) => (node.addEventListener('outroend', () => ends.push('out')), { duration: 10, css: (t: number) => `opacity: ${t}` });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const OutFrag = (pr: { label: () => any }) => <>start {pr.label()} end</>, outShown = signal(true);
    const divOut = env.mount(() => <div><Show when={outShown.get()}><OutFrag label={() => <b out:slow={{}}>bold</b>} /></Show></div>).container.querySelector('div')!;
    outShown.set(false); flush(); expect(divOut.querySelector('b')?.inert).toBe(true);
    await vi.waitFor(() => expect(ends).toEqual(['out']), { timeout: 3000, interval: 10 }); expect(html(divOut)).toBe('');

    let child!: { set(v: boolean): void; get(): boolean };
    const Check = (p: { checked?: boolean }) => ((child = bindable(p, 'checked', false)), <i>{String(child.get())}</i>);
    const parent = deep({ on: false }), rc = env.mount(() => <Check checked={parent.on} />);
    child.set(true); flush(); expect(rc.container.textContent).toBe('true');
    parent.on = true; parent.on = false; flush(); expect(rc.container.textContent).toBe('false');

    const settle = async () => { flush(); await Promise.resolve(); await Promise.resolve(); };
    const vB = signal('b'), opts = signal(['a']);
    const sel = env.mount(() => <select bind:value={vB}><For each={opts.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>).container.querySelector('select')!;
    await settle(); expect(sel.selectedIndex).toBe(-1); opts.set(['a', 'b']); await settle(); expect([sel.value, vB.get()]).toEqual(['b', 'b']);

    const top = signal('1px'), c = signal('red');
    const setProperty = env.spyOn(CSSStyleDeclaration.prototype, 'setProperty'), texts = env.spyPropWrites(CSSStyleDeclaration.prototype, 'cssText');
    const rs = env.mount(() => <div><i style="color: blue" style:top={top.get()} /><b style={{ '--c': c.get(), width: '2px' }} /></div>);
    expect([texts, setProperty.mock.calls.length]).toEqual([['color: blue; top: 1px;', '--c: red; width: 2px;'], 0]);
    top.set('2px'); c.set('blue'); flush();
    expect([setProperty.mock.calls, texts.length, rs.container.querySelector('i')!.style.top]).toEqual([[['top', '2px', undefined], ['--c', 'blue', undefined]], 2, '2px']);

    const ord2: string[] = [], act = (_: Element, n: string) => void ord2.push(`action ${n}`);
    const Child = (p: { n: string }) => (effect(() => void ord2.push(`child ${p.n}`)), <b use:act={p.n} />);
    const Parent = () => (effect(() => void ord2.push('parent')), <div use:act={'p'}><Child n="a" /></div>);
    env.mount(() => <Parent />); flush(); expect(ord2).toEqual(['action p', 'action a', 'child a', 'parent']);

    const SampleIcon = createIcon({ name: 'check', aliases: ['done'], node: [['path', { d: 'M20 6 9 17l-5-5' }], ['circle', { cx: '12', cy: '12', r: '10' }]] });
    let rootOwner: Owner | null = null, svg!: SVGElement;
    env.root(() => { rootOwner = getOwner(); svg = SampleIcon({}) as SVGElement; });
    expect([svg.tagName.toLowerCase(), svg.namespaceURI, svg.children.length, rootOwner!._first]).toEqual(['svg', 'http://www.w3.org/2000/svg', 2, null]);
    expect(attrs(svg, ['width', 'viewBox', 'stroke', 'stroke-width', 'class', 'aria-hidden'])).toEqual({ width: '24', viewBox: '0 0 24 24', stroke: 'currentColor', 'stroke-width': '2', class: 'lucide lucide-check lucide-done lucide-icon', 'aria-hidden': 'true' });
    const clicked = vi.fn();
    const first = env.mount(() => <SampleIcon size={16} color="#f00" strokeWidth={1.5} absoluteStrokeWidth nonScalingStroke class="extra" aria-label="Confirmed" onclick={clicked} />).container.querySelector('svg')!;
    expect(attrs(first, ['width', 'stroke', 'stroke-width', 'class', 'aria-label', 'aria-hidden'])).toEqual({ width: '16', stroke: '#f00', 'stroke-width': '2.25', class: 'lucide lucide-check lucide-done lucide-icon extra', 'aria-label': 'Confirmed', 'aria-hidden': null });
    expect(first.children[0]!.getAttribute('vector-effect')).toBe('non-scaling-stroke');
    first.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicked).toHaveBeenCalledOnce();
    const size = signal(14), extra = signal<Record<string, unknown>>({ fill: null, 'data-step': '1' });
    const [rSvg, sSvg] = env.mount(() => <div><SampleIcon size={size.get()} /><SampleIcon {...extra.get()} /></div>).container.querySelectorAll('svg');
    size.set(20); flush(); expect(rSvg!.getAttribute('width')).toBe('20');
    expect(attrs(sSvg!, ['fill', 'data-step', 'aria-hidden'])).toEqual({ fill: null, 'data-step': '1', 'aria-hidden': 'true' });
    extra.set({ role: 'img' }); flush(); expect(attrs(sSvg!, ['fill', 'data-step', 'role', 'aria-hidden'])).toEqual({ fill: 'none', 'data-step': null, role: 'img', 'aria-hidden': null });
    const dp = deep<Record<string, unknown>>({ size: 16, role: 'img' }); let deepSvg!: SVGElement;
    env.root(() => { deepSvg = SampleIcon(dp) as SVGElement; }); dp.size = 32; delete dp.role; flush();
    expect(attrs(deepSvg, ['width', 'role', 'aria-hidden'])).toEqual({ width: '32', role: null, 'aria-hidden': 'true' });
  });
});

describe('bindings (bind:, ref, use:, onWindow) & transitions', () => {
  it('handles bind:value/checked/group/clientWidth, select, ref, defaults, bindable, use:, and onWindow', () => {
    const text = signal('a'), n = signal<number | null>(3), on = signal(false), pick = signal('b'), many = signal<string[]>(['x']), selVal = signal('two'), elRef = signal<HTMLElement>(), show = signal(true);
    let fnRef: HTMLElement | undefined;
    const { container } = env.mount(() => (
      <div ref={(e) => (fnRef = e)}>
        <input bind:value={text} /><input type="number" bind:value={n} /><input type="checkbox" bind:checked={on} />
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
    text.set('x'); many.set([]); flush(); expect([inputs[0]!.value, inputs[5]!.checked]).toEqual(['x', false]);
    const sel = container.querySelector('select')!; sel.value = 'three'; sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect([selVal.get(), fnRef?.tagName, elRef.get()?.tagName]).toEqual(['three', 'DIV', 'SPAN']);
    show.set(false); flush(); expect(elRef.get()).toBeUndefined();

    const val = signal<unknown>(42), inp = Object.assign(document.createElement('input'), { type: 'text', value: '42' });
    const writes = env.spyPropWrites(inp, 'value', HTMLInputElement.prototype);
    env.mount(() => (bindValue(inp, val), inp)); flush(); expect(writes).toHaveLength(0);
    val.set(null); flush(); val.set(undefined); flush(); expect([inp.value, writes.length]).toEqual(['', 1]);

    const size = signal<string | undefined>(undefined), seen: string[] = [];
    const DefC = (props: { size?: string }) => { const p = defaults(props, { size: 'md' }); effect(() => void seen.push(p.size)); return null; };
    env.mount(() => <DefC size={size.get()} />); flush(); size.set('lg'); flush(); size.set(undefined); flush(); expect(seen).toEqual(['md', 'lg', 'md']);
    const parent = signal(1); let inner!: Signal<number>;
    const BindC = (props: { value?: number }) => ((inner = bindable(props, 'value', 0)), null);
    const a = env.mount(() => <BindC bind:value={parent} />); inner.set(5); expect(parent.get()).toBe(5); a.unmount();
    env.mount(() => <BindC value={parent.get()} />); inner.set(9); expect([inner.get(), parent.get()]).toEqual([9, 5]);
    parent.set(6); expect(inner.get()).toBe(6);

    const title = signal('a'), Inner = (props: { title?: string }) => <i title={props.title} />;
    const Outer = (props: { label: string; title?: string }) => { const [, rest] = splitProps(props, ['label']); return <div {...rest}><Inner {...rest} /></div>; };
    const rRest = env.mount(() => <Outer label="x" title={title.get()} />); title.set('b'); flush();
    expect([rRest.container.querySelector('div')!.title, rRest.container.querySelector('i')!.title, rRest.container.querySelector('div')!.hasAttribute('label')]).toEqual(['b', 'b', false]);

    const log: string[] = [], p = signal('a'), showAct = signal(true);
    const action: Action<HTMLElement, string> = (node, v) => (log.push(`init ${v} ${node.isConnected}`), { update: (q) => log.push(`update ${q}`), destroy: () => log.push('destroy') });
    env.mount(() => <Show when={showAct.get()}>{() => <b use:action={p.get()} />}</Show>);
    flush(); p.set('b'); flush(); showAct.set(false); flush(); expect(log).toEqual(['init a true', 'update b', 'destroy']);

    const updates: unknown[] = [], count = signal(0), listLog: string[] = [];
    env.root(() => use(document.createElement('div'), (_n, init: string | null) => (expect(init).toBeNull(), { update: (v: string | null) => void updates.push(v) }), () => (count.get() >= 2 ? 'capped' : null)));
    flush(); count.set(1); flush(); count.set(2); flush(); expect(updates).toEqual(['capped']);
    const actA: Action<HTMLElement, string> = (_n, v) => (listLog.push(`A:${v}`), { destroy: () => listLog.push('A:end') });
    const actB: Action<HTMLElement, undefined> = () => (listLog.push('B'), { destroy: () => listLog.push('B:end') });
    const u1 = env.mount(() => <div use={[actA, 'x']} />), u2 = env.mount(() => <div use={[[actA, 'y'], actB]} />);
    flush(); u1.unmount(); u2.unmount(); expect(listLog).toEqual(['A:x', 'A:y', 'B', 'A:end', 'A:end', 'B:end']);

    const winFn = vi.fn(), w = env.mount(() => (onWindow('keydown', winFn), null));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); w.unmount();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' })); expect(winFn).toHaveBeenCalledOnce();

    let notify: ResizeObserverCallback | undefined; const observed = new Set<Element>();
    vi.stubGlobal('ResizeObserver', class { constructor(cb: ResizeObserverCallback) { notify ??= cb; } observe(el: Element) { observed.add(el); } unobserve(el: Element) { observed.delete(el); } disconnect() { observed.clear(); } });
    env.defer(() => vi.unstubAllGlobals());
    const width = signal(0), ro = env.mount(() => <div class="sz" bind:clientWidth={width} />); flush();
    const el = ro.container.querySelector('.sz')!; Object.defineProperty(el, 'clientWidth', { configurable: true, value: 321 });
    notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver); expect([width.get(), observed.has(el)]).toEqual([321, true]);
    ro.unmount(); expect(observed.has(el)).toBe(false);
    Object.defineProperty(el, 'clientWidth', { configurable: true, value: 999 }); notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver); expect(width.get()).toBe(321);
    const width2 = signal(0), ro2 = env.mount(() => <div class="sz2" bind:clientWidth={width2} />); flush();
    const el2 = ro2.container.querySelector('.sz2')!; Object.defineProperty(el2, 'clientWidth', { value: 222 });
    notify!([{ target: el2 } as ResizeObserverEntry], {} as ResizeObserver); expect(width2.get()).toBe(222);
  });

  it('runs local For/Key intros & outros, matches fade/fly CSS, and handles cancellation & intro->outro handoff', async () => {
    const list = signal([1, 2]), ends: string[] = [];
    const slow = (node: Element) => (node.addEventListener('outroend', () => ends.push('out')), node.addEventListener('introend', () => ends.push('in')), { duration: 10, css: (t: number) => `opacity: ${t}` });
    const { container } = env.mount(() => <ul><For each={list.get()}>{(n) => <li transition:slow={{}}>{n()}</li>}</For></ul>);
    flush(); list.set([1, 2, 3]); flush(); await vi.waitFor(() => expect(ends).toEqual(['in']), { timeout: 3000, interval: 10 });
    list.set([1, 3]); flush(); expect(container.querySelectorAll('li')).toHaveLength(3);
    await vi.waitFor(() => expect(ends).toEqual(['in', 'out']), { timeout: 3000, interval: 10 }); expect(container.textContent).toBe('13');
    const k = signal(1), keyEnds: number[] = [];
    const kt = (node: Element) => (node.addEventListener('introend', () => keyEnds.push(k.peek())), { duration: 10, css: (x: number) => `opacity: ${x}` });
    env.mount(() => <Key when={k.get()}><div in:kt={{}}>{k.get()}</div></Key>);
    flush(); k.set(2); flush(); await vi.waitFor(() => expect(keyEnds).toEqual([2]), { timeout: 3000, interval: 10 });
    const elCss = env.bodyDiv(); elCss.style.opacity = '1';
    expect(fade(elCss, { duration: 160 }).css!(0.5, 0.5)).toBe('opacity: 0.5');
    const f = fly(elCss, { y: 8 }); expect([f.css!(0.5, 0.5).replace(/\s+/g, ' ').trim(), f.duration]).toEqual(['transform: translate(0px, 4px); opacity: 0.5', 400]);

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
    sR.show.set(false); flush(); await Promise.resolve(); animsR[0]!.onfinish!(); expect(elReuse.inert).toBe(true);
    const otherRoot = document.createElement('div'); sR.unmount(); otherRoot.appendChild(elReuse); animsR[1]!.onfinish!();
    expect([animsR[1]!.cancel.mock.calls.length, elReuse.inert, elReuse.parentNode === otherRoot]).toEqual([1, false, true]);

    const elPre = document.createElement('div'), animsPre = env.stubAnimate(elPre), preEnd = vi.fn();
    elPre.addEventListener('introend', preEnd);
    const sPre = mountShow(elPre, 1, { duration: 40, css: (x) => `opacity: ${x}` });
    sPre.show.set(true); flush(); sPre.unmount(); await Promise.resolve(); expect([animsPre.length, preEnd.mock.calls.length]).toEqual([0, 0]);

    const elH = document.createElement('div'), animsH = env.stubAnimate(elH);
    const sH = mountShow(elH, 3, { duration: 100, css: (x) => `opacity: ${x}` });
    sH.show.set(true); flush(); await Promise.resolve(); animsH[0]!.onfinish!(); animsH[1]!.currentTime = 50;
    sH.show.set(false); flush(); await Promise.resolve(); animsH[2]!.onfinish!();
    expect([animsH[1]!.cancel.mock.calls.length, animsH[3]!.opts?.duration]).toEqual([1, 50]);
    animsH[3]!.onfinish!(); expect(elH.parentNode).toBeNull();

    const cLeave = document.createElement('div');
    rawRender(() => { const d = document.createElement('div'); setLeave(d, () => {}); return d; }, cLeave)();
    expect(cLeave.childNodes).toHaveLength(0);
  });
});
