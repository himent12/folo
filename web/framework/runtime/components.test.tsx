// @vitest-environment happy-dom
// Component semantics: propJsx claiming/scoping/forwarding/recovery, porting regressions, and createIcon.
import { describe, expect, it, vi } from 'vitest';
import { bindable, computed, createContext, createUniqueId, deep, defaults, Dynamic, effect, flush, For, getOwner, mergeProps, onCleanup, Show, signal, splitProps, type Owner } from 'fw';
import { createIcon } from './icon';
import { attrs, html, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

function makeTracked(text = 'x') {
  const c = { mounts: 0, destroys: 0 };
  const Comp = () => (c.mounts++, onCleanup(() => c.destroys++), <em>{text}</em>);
  return { Comp, c, tuple: () => [c.mounts, c.destroys] as [number, number], reset: () => ((c.mounts = 0), (c.destroys = 0)) };
}

describe('propJsx', () => {
  it('memoizes conditional JSX props, keeps distinct multi-insertion DOM nodes, preserves callbacks, and propagates context', () => {
    const CTX = createContext('missing');
    let mounts = 0, destroys = 0, ctxSeen = '';
    const act = () => (mounts++, { destroy: () => void destroys++ });
    const Leaf = () => ((ctxSeen = CTX.get()), <em use:act>ok</em>);
    const RowBox = (props: { control?: JSX.Element; extra?: string }) => (CTX.set('from-row'), <section data-extra={props.extra}>{props.control ? <div class="ctl">{props.control}</div> : null}</section>);
    const extra = signal('a');
    const v1 = env.mount(() => <RowBox {...{ extra: extra.get() }} control={<Leaf />} />);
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

    // Dynamic + multi-hop splitProps/defaults/mergeProps preserves context and hides internal symbols.
    const DCTX = createContext('missing');
    let dCtx = '', dMounts = 0, dDestroys = 0;
    const DLeaf = () => ((dCtx = DCTX.get()), dMounts++, onCleanup(() => dDestroys++), <i>leaf</i>);
    const InnerConsumer = (props: { control?: JSX.Element; label?: string }) => {
      DCTX.set('inner-ctx');
      const p = defaults(props, { label: 'def' });
      const [local, rest] = splitProps(p, ['label']);
      expect(Reflect.ownKeys(mergeProps(p)).filter((k) => typeof k === 'symbol')).toEqual([]);
      expect(Reflect.ownKeys(rest).filter((k) => typeof k === 'symbol')).toEqual([]);
      return <section data-label={local.label}>{rest.control ? <div class="ctl">{rest.control}</div> : null}</section>;
    };
    const MidForward = (props: { control?: JSX.Element; tag?: string }) => { DCTX.set('mid-ctx'); const [, rest] = splitProps(props, ['tag']); return <InnerConsumer {...rest} />; };
    const showDyn = signal(true);
    const v3 = env.mount(() => <Dynamic component={showDyn.get() ? MidForward : null} control={<DLeaf />} />);
    flush(); expect([dCtx, dMounts, dDestroys]).toEqual(['inner-ctx', 1, 0]);
    showDyn.set(false); flush(); expect(dDestroys).toBe(1);
    showDyn.set(true); flush(); expect([dMounts, v3.container.querySelector('.ctl i')?.textContent]).toEqual([2, 'leaf']);
    v3.unmount(); expect(dDestroys).toBe(2);
  });

  it('disposes hidden nested/array slots and recovers after throwing cleanups', () => {
    const t = makeTracked('ok'), a = signal(false), showBody = signal(true);
    const ElseIfHost = (props: { body?: JSX.Element }) => <div>{a.get() ? <span>A</span> : props.body ? <b>{props.body}</b> : null}</div>;
    const ve = env.mount(() => <ElseIfHost body={showBody.get() ? <t.Comp /> : null} />);
    flush(); expect(t.tuple()).toEqual([1, 0]);
    a.set(true); flush(); expect(t.tuple()).toEqual([1, 1]);
    a.set(false); flush(); expect(t.tuple()).toEqual([2, 1]);
    showBody.set(false); flush(); expect(t.tuple()).toEqual([2, 2]);
    ve.unmount();

    t.reset();
    const RepComputed = (props: { slot: JSX.Element }) => { const both = computed(() => [props.slot, props.slot]); return <div>{both.get()}</div>; };
    const vr = env.mount(() => <RepComputed slot={<t.Comp />} />);
    flush(); expect([vr.container.querySelectorAll('em').length, t.tuple()]).toEqual([2, [2, 0]]);
    vr.unmount(); expect(t.c.destroys).toBe(2);

    for (const chained of [false, true]) {
      env.subcase(() => {
        const o = signal(true);
        let armed = true;
        const Flaky = () => (onCleanup(() => { if (armed) { armed = false; throw new Error('cleanup boom'); } }), <em>flaky</em>);
        const Host = (props: { slot: JSX.Element }) => {
          const inner = computed(() => (o.get() ? props.slot : null));
          const val = chained ? computed(() => inner.get()) : inner;
          return <div>{val.get()}</div>;
        };
        const v = env.mount(() => <Host slot={<Flaky />} />);
        flush(); o.set(false); expect(() => flush()).toThrow('cleanup boom');
        o.set(true); expect(() => flush()).not.toThrow();
        expect(v.container.querySelector('em')?.textContent).toBe('flaky');
      });
    }
  });
});

describe('Svelte porting regressions', () => {
  it('builds conditional branches once in document order, splits fragment text runs, and preserves split parts/outros', async () => {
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
    const button = () => (snipMade.push('button'), <button>btn</button>);
    const Frag = () => <>start {a.get()} mid {b.get()} end</>;
    const d2 = env.mount(() => <div><Frag /></div>).container.querySelector('div')!;
    a.set(() => button); flush();
    const btn = d2.querySelector('button')!; btn.dataset.state = 'pressed';
    b.set(Object.assign(document.createElement('i'), { textContent: 'i' })); flush();
    expect([d2.textContent, btn.dataset.state, snipMade, d2.querySelector('button')]).toEqual(['start btn mid i end', 'pressed', ['button'], btn]);
    b.set('plain'); flush(); expect([d2.querySelector('button'), snipMade]).toEqual([btn, ['button']]);

    const ends: string[] = [];
    const slow = (node: Element) => (node.addEventListener('outroend', () => ends.push('out')), { duration: 10, css: (t: number) => `opacity: ${t}` });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const OutFrag = (pr: { label: () => any }) => <>start {pr.label()} end</>;
    const outShown = signal(true);
    const divOut = env.mount(() => <div><Show when={outShown.get()}><OutFrag label={() => <b out:slow={{}}>bold</b>} /></Show></div>).container.querySelector('div')!;
    outShown.set(false); flush(); expect(divOut.querySelector('b')?.inert).toBe(true);
    await vi.waitFor(() => expect(ends).toEqual(['out']), { timeout: 3000, interval: 10 });
    expect(html(divOut)).toBe('');
  });

  it('handles unbound bindable, select init_select, cssText-then-setProperty, and component effect deferral', async () => {
    let child!: { set(v: boolean): void; get(): boolean };
    const Check = (p: { checked?: boolean }) => ((child = bindable(p, 'checked', false)), <i>{String(child.get())}</i>);
    const parent = deep({ on: false }), rc = env.mount(() => <Check checked={parent.on} />);
    child.set(true); flush(); expect(rc.container.textContent).toBe('true');
    parent.on = true; parent.on = false; flush(); expect(rc.container.textContent).toBe('false');

    const settle = async () => { flush(); await Promise.resolve(); await Promise.resolve(); };
    const vB = signal('b'), opts = signal(['a']);
    const sel = env.mount(() => <select bind:value={vB}><For each={opts.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>).container.querySelector('select')!;
    await settle(); expect(sel.selectedIndex).toBe(-1);
    opts.set(['a', 'b']); await settle(); expect([sel.value, vB.get()]).toEqual(['b', 'b']);

    const top = signal('1px'), c = signal('red');
    const setProperty = env.spyOn(CSSStyleDeclaration.prototype, 'setProperty'), texts = env.spyPropWrites(CSSStyleDeclaration.prototype, 'cssText');
    const rs = env.mount(() => <div><i style="color: blue" style:top={top.get()} /><b style={{ '--c': c.get(), width: '2px' }} /></div>);
    expect([texts, setProperty.mock.calls.length]).toEqual([['color: blue; top: 1px;', '--c: red; width: 2px;'], 0]);
    top.set('2px'); c.set('blue'); flush();
    expect([setProperty.mock.calls, texts.length, rs.container.querySelector('i')!.style.top]).toEqual([[['top', '2px', undefined], ['--c', 'blue', undefined]], 2, '2px']);

    const order: string[] = [];
    const act = (_: Element, n: string) => void order.push(`action ${n}`);
    const Child = (p: { n: string }) => (effect(() => void order.push(`child ${p.n}`)), <b use:act={p.n} />);
    const Parent = () => (effect(() => void order.push('parent')), <div use:act={'p'}><Child n="a" /></div>);
    env.mount(() => <Parent />); flush();
    expect(order).toEqual(['action p', 'action a', 'child a', 'parent']);
  });
});

describe('createIcon', () => {
  const SampleIcon = createIcon({ name: 'check', aliases: ['done'], node: [['path', { d: 'M20 6 9 17l-5-5' }], ['circle', { cx: '12', cy: '12', r: '10' }]] });

  it('clones static defaults without renderEffect, applies overrides/a11y/events, and tracks reactive/spread/deep/nullish props', () => {
    let rootOwner: Owner | null = null, svg!: SVGElement;
    env.root(() => { rootOwner = getOwner(); svg = SampleIcon({}) as SVGElement; });
    expect([svg.tagName.toLowerCase(), svg.namespaceURI, svg.children.length, rootOwner!._first]).toEqual(['svg', 'http://www.w3.org/2000/svg', 2, null]);
    expect(attrs(svg, ['width', 'viewBox', 'stroke', 'stroke-width', 'class', 'aria-hidden'])).toEqual({
      width: '24', viewBox: '0 0 24 24', stroke: 'currentColor', 'stroke-width': '2', class: 'lucide lucide-check lucide-done lucide-icon', 'aria-hidden': 'true',
    });

    const clicked = vi.fn();
    const first = env.mount(() => <SampleIcon size={16} color="#f00" strokeWidth={1.5} absoluteStrokeWidth nonScalingStroke class="extra" aria-label="Confirmed" onclick={clicked} />).container.querySelector('svg')!;
    expect(attrs(first, ['width', 'stroke', 'stroke-width', 'class', 'aria-label', 'aria-hidden'])).toEqual({
      width: '16', stroke: '#f00', 'stroke-width': '2.25', class: 'lucide lucide-check lucide-done lucide-icon extra', 'aria-label': 'Confirmed', 'aria-hidden': null,
    });
    expect(first.children[0]!.getAttribute('vector-effect')).toBe('non-scaling-stroke');
    first.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicked).toHaveBeenCalledOnce();

    const size = signal(14), extra = signal<Record<string, unknown>>({ fill: null, 'data-step': '1' });
    const [rSvg, sSvg] = env.mount(() => <div><SampleIcon size={size.get()} /><SampleIcon {...extra.get()} /></div>).container.querySelectorAll('svg');
    size.set(20); flush(); expect(rSvg!.getAttribute('width')).toBe('20');
    expect(attrs(sSvg!, ['fill', 'data-step', 'aria-hidden'])).toEqual({ fill: null, 'data-step': '1', 'aria-hidden': 'true' });
    extra.set({ role: 'img' }); flush(); expect(attrs(sSvg!, ['fill', 'data-step', 'role', 'aria-hidden'])).toEqual({ fill: 'none', 'data-step': null, role: 'img', 'aria-hidden': null });

    const dp = deep<Record<string, unknown>>({ size: 16, role: 'img' });
    let deepSvg!: SVGElement;
    env.root(() => { deepSvg = SampleIcon(dp) as SVGElement; });
    dp.size = 32; delete dp.role; flush();
    expect(attrs(deepSvg, ['width', 'role', 'aria-hidden'])).toEqual({ width: '32', role: null, 'aria-hidden': 'true' });
  });
});
