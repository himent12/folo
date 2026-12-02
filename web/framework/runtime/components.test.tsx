// @vitest-environment happy-dom
// Component semantics: propJsx claiming/scoping/forwarding/recovery, porting regressions (branch order, text runs,
// bindable, select init_select, cssText/setProperty, effect deferral), and createIcon.
import { describe, expect, it, vi } from 'vitest';
import { bindable, computed, createContext, createUniqueId, deep, defaults, Dynamic, effect, flush, For, getOwner, mergeProps, onCleanup, onMount, Show, signal, splitProps, type Owner } from 'fw';
import { createIcon } from './icon';
import { attrs, expectSameNodes, html, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

function makeTracked(tag: 'span' | 'em' | 'i' = 'em', text = 'x') {
  const counts = { mounts: 0, destroys: 0 };
  const Comp = () => {
    counts.mounts++;
    onCleanup(() => counts.destroys++);
    return tag === 'span' ? <span>{text}</span> : tag === 'i' ? <i>{text}</i> : <em>{text}</em>;
  };
  return { Comp, counts, tuple: () => [counts.mounts, counts.destroys] as [number, number], reset: () => ((counts.mounts = 0), (counts.destroys = 0)) };
}

function makeFlaky(msg: string, text: string) {
  let armed = true;
  return () => {
    onCleanup(() => { if (armed) { armed = false; throw new Error(msg); } });
    return <em>{text}</em>;
  };
}

describe('propJsx', () => {
  it('memoizes conditional JSX props, keeps distinct multi-insertion DOM nodes, preserves callbacks, and propagates owner/context', () => {
    const CTX = createContext('missing');
    let mounts = 0, destroys = 0, ctxSeen = '';
    const act = () => (mounts++, { destroy: () => void destroys++ });
    const Leaf = () => ((ctxSeen = CTX.get()), <em use:act>ok</em>);
    const RowBox = (props: { control?: JSX.Element; extra?: string }) => (CTX.set('from-row'), <section data-extra={props.extra}>{props.control ? <div class="ctl">{props.control}</div> : null}</section>);
    const extra = signal('a');
    const v1 = env.mount(() => <RowBox {...{ extra: extra.get() }} control={<Leaf />} />);
    flush(); expect([mounts, destroys, ctxSeen, v1.container.querySelector('.ctl em')?.textContent]).toEqual([1, 0, 'from-row', 'ok']);
    v1.unmount(); expect(destroys).toBe(1);

    const t = makeTracked('span', 'hi'), open = signal(false);
    const GateBox = (props: { body?: JSX.Element }) => <div>{open.get() ? <div class="body">{props.body}</div> : null}</div>;
    const v2 = env.mount(() => <GateBox body={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([0, 0]);
    open.set(true); flush(); expect(t.tuple()).toEqual([1, 0]);
    open.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    open.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v2.unmount(); expect(t.counts.destroys).toBe(2);

    const Dual = (props: { slot: JSX.Element }) => <><div class="a">{props.slot}</div><div class="b">{props.slot}</div></>;
    const d1 = env.mount(() => <Dual slot={<em>slot</em>} />);
    flush(); expect([d1.container.querySelector('.a em')?.textContent, d1.container.querySelector('.b em')?.textContent]).toEqual(['slot', 'slot']);

    const DualCond = (props: { slot?: JSX.Element }) => <>{props.slot ? <><div class="a">{props.slot}</div><div class="b">{props.slot}</div></> : null}</>;
    const d2 = env.mount(() => <DualCond slot={<em>both</em>} />);
    flush(); expect([d2.container.querySelector('.a em')?.textContent, d2.container.querySelector('.b em')?.textContent]).toEqual(['both', 'both']);

    const show = signal(false), seen: boolean[] = [];
    const cb = (arg: { ok: boolean }) => (seen.push(arg.ok), <span>{arg.ok ? 'yes' : 'no'}</span>);
    const Consumer = (props: { slot: JSX.Element | ((arg: { ok: boolean }) => JSX.Element) }) => <div>{typeof props.slot === 'function' ? props.slot({ ok: true }) : props.slot}</div>;
    const d3 = env.mount(() => <Consumer slot={show.get() ? <em>elem</em> : cb} />);
    flush(); expect([seen, d3.container.textContent]).toEqual([[true], 'yes']);
    show.set(true); flush(); expect(d3.container.querySelector('em')?.textContent).toBe('elem');

    const mLog: string[] = [], dLog: string[] = [];
    const Tag = (props: { name: string }) => (mLog.push(props.name), onCleanup(() => dLog.push(props.name)), <b>{props.name}</b>);
    const flag = signal(false), gOpen = signal(true);
    const Card = (props: { body: JSX.Element }) => <div class="card">{props.body}</div>;
    const c1 = env.mount(() => <Card body={flag.get() ? <Tag name="B" /> : <Tag name="A" />} />);
    flush(); expect([mLog, dLog]).toEqual([['A'], []]);
    flag.set(true); flush(); expect([mLog, dLog, c1.container.textContent]).toEqual([['A', 'B'], ['A'], 'B']);
    c1.unmount(); expect(dLog).toEqual(['A', 'B']);

    mLog.length = dLog.length = 0; flag.set(false);
    const BareGate = (props: { body: JSX.Element }) => <div>{gOpen.get() ? props.body : null}</div>;
    env.mount(() => <BareGate body={flag.get() ? <Tag name="B" /> : <Tag name="A" />} />);
    flush(); expect(mLog).toEqual(['A']);
    flag.set(true); flush(); expect([mLog, dLog]).toEqual([['A', 'B'], ['A']]);
    gOpen.set(false); flush(); expect(dLog).toEqual(['A', 'B']);

    // Dynamic + splitProps + defaults preserves context, disposes on swap, and hides internal symbols.
    const DCTX = createContext('missing');
    let dCtxSeen = '', leafMounts = 0, leafDestroys = 0;
    const DLeaf = () => ((dCtxSeen = DCTX.get()), leafMounts++, onCleanup(() => leafDestroys++), <i>leaf</i>);
    const RowChild = (props: { control?: JSX.Element; label?: string }) => {
      DCTX.set('from-row');
      const p = defaults(props, { label: 'def' });
      const [local, rest] = splitProps(p, ['label']);
      expect(Reflect.ownKeys(mergeProps(p)).filter((k) => typeof k === 'symbol')).toEqual([]);
      expect(Reflect.ownKeys(rest).filter((k) => typeof k === 'symbol')).toEqual([]);
      return <section data-label={local.label}>{rest.control ? <div class="ctl">{rest.control}</div> : null}</section>;
    };
    const showDyn = signal(true);
    const v3 = env.mount(() => <Dynamic component={showDyn.get() ? RowChild : null} control={<DLeaf />} />);
    flush(); expect([dCtxSeen, leafMounts, leafDestroys]).toEqual(['from-row', 1, 0]);
    showDyn.set(false); flush(); expect(leafDestroys).toBe(1);
    showDyn.set(true); flush(); expect([leafMounts, v3.container.querySelector('.ctl i')?.textContent]).toEqual([2, 'leaf']);
    v3.unmount(); expect(leafDestroys).toBe(2);
  });

  it('disposes hidden aliased/nested-cond props, isolates multi-hop forwarding, and recovers after throwing cleanups', () => {
    type Slot = JSX.Element;
    const t = makeTracked('em', 'x'), open = signal(true);
    const AliasedGate = (props: { value: Slot }) => <div>{open.get() ? props.value : null}</div>;
    const v1 = env.mount(() => <AliasedGate value={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([1, 0]);
    open.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    open.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v1.unmount(); expect(t.counts.destroys).toBe(2);

    t.reset();
    const outerOpen = signal(true);
    const NestedCond = (props: { body?: JSX.Element }) => <div>{outerOpen.get() ? <section>{props.body ? <b>{props.body}</b> : null}</section> : null}</div>;
    const v2 = env.mount(() => <NestedCond body={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([1, 0]);
    outerOpen.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    outerOpen.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v2.unmount(); expect(t.counts.destroys).toBe(2);

    t.reset();
    const ArrayDual = (props: { body: JSX.Element }) => <div>{[props.body, props.body]}</div>;
    const v3 = env.mount(() => <ArrayDual body={<t.Comp />} />);
    flush(); expect([v3.container.querySelectorAll('em').length, t.tuple()]).toEqual([2, [2, 0]]);
    v3.unmount(); expect(t.counts.destroys).toBe(2);

    const CTX = createContext('missing');
    let seenCtx = '', mounts = 0, destroys = 0;
    const CtxLeaf = () => ((seenCtx = CTX.get()), mounts++, onCleanup(() => destroys++), <i>ok</i>);
    const InnerConsumer = (props: { control?: JSX.Element }) => (CTX.set('inner-ctx'), (() => { const m = mergeProps({ extra: 'def' }, props); return <section>{m.control ? <div class="c">{m.control}</div> : null}</section>; })());
    const MidForward = (props: { control?: JSX.Element; tag?: string }) => { CTX.set('mid-ctx'); const [, rest] = splitProps(props, ['tag']); return <InnerConsumer {...rest} />; };
    const showDyn = signal(true), dynExtra = signal('e1');
    env.mount(() => <Dynamic {...{ extra: dynExtra.get() }} component={showDyn.get() ? MidForward : null} control={<CtxLeaf />} />);
    flush(); expect([seenCtx, mounts, destroys]).toEqual(['inner-ctx', 1, 0]);
    showDyn.set(false); flush(); expect(destroys).toBe(1);

    const NEST = createContext('none');
    let deepCtx = ''; mounts = destroys = 0;
    const Deep = () => ((deepCtx = NEST.get()), mounts++, onCleanup(() => destroys++), <u>deep</u>);
    const InnerBadge = (props: { badge?: JSX.Element }) => (NEST.set('from-inner'), <span>{props.badge ? <b>{props.badge}</b> : null}</span>);
    const PassChild = (props: { control?: JSX.Element }) => <div class="pass">{props.control}</div>;
    const OuterBox = (props: { control?: JSX.Element }) => (NEST.set('from-outer'), <article>{props.control ? <PassChild {...props} /> : null}</article>);
    const v5 = env.mount(() => <OuterBox {...{ extra: dynExtra.get() }} control={<InnerBadge badge={<Deep />} />} />);
    flush(); expect([deepCtx, mounts, destroys]).toEqual(['from-inner', 1, 0]);
    v5.unmount(); expect(destroys).toBe(1);

    // Sibling cleanups, direct/chained computed throw recovery, chained else-if/nested cond, pair cleanup throw, repeated computed reads.
    const sib = makeTracked('span', 'leaf');
    const SiblingHost = (props: { slot: JSX.Element }) => <><div>{props.slot}</div><div>{props.slot}</div><sib.Comp /></>;
    const vs = env.mount(() => <SiblingHost slot={<sib.Comp />} />);
    flush(); expect(vs.container.querySelectorAll('span')).toHaveLength(3);
    vs.unmount(); expect(sib.counts.destroys).toBe(3);

    for (const chained of [false, true]) {
      env.subcase(() => {
        const o = signal(true), Flaky = makeFlaky(chained ? 'chain cleanup boom' : 'cleanup boom', chained ? 'chain' : 'flaky');
        const Host = (props: { slot: JSX.Element }) => {
          const inner = computed(() => (o.get() ? props.slot : null));
          const val = chained ? computed(() => inner.get()) : inner;
          return <div>{val.get()}</div>;
        };
        const v = env.mount(() => <Host slot={<Flaky />} />);
        flush(); expect(v.container.querySelector('em')?.textContent).toBe(chained ? 'chain' : 'flaky');
        o.set(false); expect(() => flush()).toThrow(chained ? 'chain cleanup boom' : 'cleanup boom');
        o.set(true); expect(() => flush()).not.toThrow();
        expect(v.container.querySelector('em')?.textContent).toBe(chained ? 'chain' : 'flaky');
      });
    }

    const ti = makeTracked('i', 'ok'), a = signal(false), showBody = signal(true);
    const ElseIfHost = (props: { body?: JSX.Element }) => <div>{a.get() ? <span>A</span> : props.body ? <b>{props.body}</b> : null}</div>;
    const ve = env.mount(() => <ElseIfHost body={showBody.get() ? <ti.Comp /> : null} />);
    flush(); expect(ti.tuple()).toEqual([1, 0]);
    a.set(true); flush(); expect(ti.tuple()).toEqual([1, 1]);
    a.set(false); flush(); expect(ti.tuple()).toEqual([2, 1]);
    showBody.set(false); flush(); expect(ti.tuple()).toEqual([2, 2]);
    showBody.set(true); flush(); expect([ti.tuple(), ve.container.querySelector('b i')?.textContent]).toEqual([[3, 2], 'ok']);
    ve.unmount(); expect(ti.counts.destroys).toBe(3);

    ti.reset();
    const outSig = signal(true);
    const DirectNested = (props: { body?: JSX.Element }) => <div>{outSig.get() ? (props.body ? <b>{props.body}</b> : null) : null}</div>;
    const vn = env.mount(() => <DirectNested body={<ti.Comp />} />);
    flush(); expect(ti.tuple()).toEqual([1, 0]);
    outSig.set(false); flush(); expect(ti.tuple()).toEqual([1, 1]);
    outSig.set(true); flush(); expect(ti.tuple()).toEqual([2, 1]);
    vn.unmount(); expect(ti.counts.destroys).toBe(2);

    const pairOpen = signal(true);
    let secondCleaned = 0;
    const BadFirst = () => (onCleanup(() => { throw new Error('first boom'); }), <b>first</b>);
    const GoodSecond = () => (onCleanup(() => secondCleaned++), <i>second</i>);
    const PairHost = (props: { first: JSX.Element; second: JSX.Element }) => { const both = computed(() => [props.first, props.second]); return <section>{pairOpen.get() ? <div>{both.get()}</div> : null}</section>; };
    const vp = env.mount(() => <PairHost first={<BadFirst />} second={<GoodSecond />} />);
    flush(); expect([vp.container.querySelector('b')?.textContent, vp.container.querySelector('i')?.textContent]).toEqual(['first', 'second']);
    pairOpen.set(false); expect(() => flush()).toThrow('first boom'); expect(secondCleaned).toBe(1);

    const rep = makeTracked('em', 'leaf');
    const RepComputed = (props: { slot: JSX.Element }) => { const both = computed(() => [props.slot, props.slot]); return <div>{both.get()}</div>; };
    const vr = env.mount(() => <RepComputed slot={<rep.Comp />} />);
    flush(); expect(vr.container.querySelectorAll('em')).toHaveLength(2);
    vr.unmount(); expect(rep.counts.destroys).toBe(2);
  });
});

describe('Svelte porting regressions', () => {
  it('builds conditional/Show/snippet branches once in document order and settles branches before effects', () => {
    let made = 0;
    const Leaf = () => (made++, <b>leaf</b>), Box = (p: { children?: JSX.Element }) => <div>{p.children}</div>, on = signal(false);
    const r1 = env.mount(() => <Box>{on.get() ? <Leaf /> : null}</Box>);
    expect(made).toBe(0);
    on.set(true); flush(); expect([made, html(r1.container)]).toEqual([1, '<div><b>leaf</b></div>']);
    on.set(false); flush(); on.set(true); flush(); expect(made).toBe(2);

    made = 0; on.set(false); env.mount(() => <Box><Show when={on.get()}><Leaf /></Show></Box>);
    on.set(true); flush(); expect(made).toBe(1);

    made = 0; on.set(false);
    const body = () => <>{on.get() ? <Leaf /> : null}</>, Panel = (p: { body: () => JSX.Element }) => <section>{p.body()}</section>;
    env.mount(() => <div>{body()}<Panel body={body} /></div>);
    on.set(true); flush(); expect(made).toBe(2);

    const order: string[] = [], ids: string[] = [];
    const A = (p: { n: string; children?: JSX.Element }) => (order.push(p.n), ids.push(createUniqueId()), <i>{p.children}</i>);
    const c = signal(true);
    env.mount(() => <A n="page">{c.get() ? <A n="cond" /> : null}<A n="static" /></A>);
    const num = (id: string) => Number(id.slice(1));
    expect([order, num(ids[1]!), num(ids[2]!)]).toEqual([['page', 'cond', 'static'], num(ids[0]!) + 1, num(ids[0]!) + 2]);

    order.length = 0;
    const PanelC = (p: { children?: JSX.Element }) => <section>{p.children}</section>;
    const Page = (p: { children?: JSX.Element }) => <main>{p.children}</main>, data = signal(false);
    env.mount(() => <Page>{data.get() ? <A n="callout" /> : null}<PanelC>{data.get() ? <A n="curves" /> : null}</PanelC><PanelC>{data.get() ? <A n="matrix" /> : null}</PanelC></Page>);
    data.set(true); flush(); expect(order).toEqual(['callout', 'curves', 'matrix']);

    const short = signal<{ scratch: boolean } | null>({ scratch: true });
    const r = env.mount(() => <Box>{short.get() ? <span>{short.get()!.scratch ? 'short' : 'warmup'}</span> : null}<i /></Box>);
    expect(r.container.textContent).toBe('short');
    short.set(null); expect(() => flush()).not.toThrow(); expect(r.container.textContent).toBe('');
    short.set({ scratch: false }); flush(); expect(r.container.textContent).toBe('warmup');
  });

  it('splits fragment text runs cleanly, preserves prior split parts/outros/For moves, and handles snippet ternaries', async () => {
    const v = signal<JSX.Element>('text'), shown = signal(true);
    const d1 = env.mount(() => <div><Show when={shown.get()}><>start {v.get()} end</></Show><i>last</i></div>).container.querySelector('div')!;
    expect(d1.textContent).toBe('start text endlast');
    v.set(Object.assign(document.createElement('b'), { textContent: 'bold' })); flush(); expect(html(d1)).toBe('start <b>bold</b> end<i>last</i>');
    shown.set(false); flush(); expect(html(d1)).toBe('<i>last</i>');
    shown.set(true); flush(); expect(d1.textContent).toBe('start bold endlast');
    v.set('plain'); flush(); expect(d1.textContent).toBe('start plain endlast');
    shown.set(false); flush(); expect(html(d1)).toBe('<i>last</i>');

    const a = signal<JSX.Element>('a'), b = signal<JSX.Element>('b'), made: string[] = [];
    const button = () => (made.push('button'), <button>btn</button>), em = () => (made.push('em'), <em>em</em>);
    const Frag = () => <>start {a.get()} mid {b.get()} end</>;
    const d2 = env.mount(() => <div><Frag /></div>).container.querySelector('div')!;
    a.set(() => button); flush();
    const btn = d2.querySelector('button')!; btn.dataset.state = 'pressed';
    const mkI = () => Object.assign(document.createElement('i'), { textContent: 'i' });
    b.set(mkI()); flush();
    expect([d2.textContent, btn.dataset.state, made]).toEqual(['start btn mid i end', 'pressed', ['button']]);
    expect(d2.querySelector('button')).toBe(btn);
    b.set('plain'); flush(); expect(d2.querySelector('button')).toBe(btn); expect(made).toEqual(['button']);

    made.length = 0; a.set([button, [' and ', em]] as unknown as JSX.Element); flush();
    expect(d2.textContent).toBe('start btn and em mid plain end');
    const btn2 = d2.querySelector('button')!, em2 = d2.querySelector('em')!;
    b.set(mkI()); flush(); expect(d2.querySelector('button')).toBe(btn2); expect(d2.querySelector('em')).toBe(em2); expect(made).toEqual(['button', 'em']);
    a.set([em, button, button] as unknown as JSX.Element); flush();
    expect([d2.textContent, made]).toEqual(['start embtnbtn mid i end', ['button', 'em', 'em', 'button', 'button']]);
    const buttons = [...d2.querySelectorAll('button')];
    b.set('plain'); flush(); expectSameNodes([...d2.querySelectorAll('button')], buttons); expect(made).toHaveLength(5);
    a.set([] as unknown as JSX.Element); flush(); expect(d2.textContent).toBe('start  mid plain end');

    let innerMade = 0;
    const inner = () => (innerMade++, <input />), outer = () => [[inner]] as unknown as JSX.Element;
    a.set([outer] as unknown as JSX.Element); flush();
    const inp = d2.querySelector('input')!; inp.value = 'typed';
    b.set(mkI()); flush(); expect(d2.querySelector('input')).toBe(inp); expect([inp.value, innerMade]).toEqual(['typed', 1]);
    a.set('gone'); flush(); expect([d2.querySelector('input'), d2.textContent]).toEqual([null, 'start gone mid i end']);

    const rows = signal(['x', 'y', 'z']), rv = signal<JSX.Element>('t');
    const p = env.mount(() => <p><For each={rows.get()}>{(r) => <>{r()}:{rv.get()};</>}</For></p>).container.querySelector('p')!;
    expect(p.textContent).toBe('x:t;y:t;z:t;');
    const snip = () => <b>B</b>;
    rv.set(() => snip); flush(); expect(p.textContent).toBe('x:B;y:B;z:B;');
    rows.set(['z', 'x', 'y']); flush(); expect(p.textContent).toBe('z:B;x:B;y:B;');
    rows.set([]); flush(); expect(p.textContent).toBe('');

    const ends: string[] = [];
    const slow = (node: Element) => (node.addEventListener('outroend', () => ends.push('out')), { duration: 10, css: (t: number) => `opacity: ${t}` });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const OutFrag = (pr: { label: () => any }) => <>start {pr.label()} end</>;
    const outShown = signal(true);
    const divOut = env.mount(() => <div><Show when={outShown.get()}><OutFrag label={() => <b out:slow={{}}>bold</b>} /></Show></div>).container.querySelector('div')!;
    expect(html(divOut)).toBe('start <b>bold</b> end');
    outShown.set(false); flush(); expect([divOut.querySelector('b')?.inert, divOut.textContent]).toEqual([true, 'start bold end']);
    await vi.waitFor(() => expect(ends).toEqual(['out']), { timeout: 3000, interval: 10 });
    expect(html(divOut)).toBe('');

    const sa = signal(true), sb = signal(true), sc = signal('c');
    const p1 = env.mount(() => <p>{sa.get() ? <b /> : null}{' '}{sb.get() ? <i /> : null}{' '}{sc.get()}</p>).container.querySelector('p')!;
    expect(html(p1)).toBe('<b></b> <i></i> c');
    sc.set('d'); sa.set(false); flush(); expect(html(p1)).toBe(' <i></i> d');

    let m2 = 0;
    const snA = () => (m2++, <b>a</b>), snB = () => (m2++, <i>b</i>);
    expect([html(env.mount(() => <p>{snA()}{snB()}</p>).container.querySelector('p')!), m2]).toEqual(['<b>a</b><i>b</i>', 2]);

    m2 = 0;
    const link = () => (m2++, <a>run</a>), x = signal('7m');
    const span = env.mount(() => <span>{' '}{link()} ({x.get()}) and</span>).container.querySelector('span')!;
    expect([[...span.childNodes].filter((n) => n.nodeType === 3 && (n as Text).data !== '').map((n) => (n as Text).data), m2]).toEqual([[' ', ' (7m) and'], 1]);
    const tail = [...span.childNodes].find((n) => n.nodeType === 3 && (n as Text).data === ' (7m) and');
    x.set('8m'); flush(); expect([tail!.textContent, m2]).toEqual([' (8m) and', 1]);

    m2 = 0;
    const Tag = () => (m2++, <b>t</b>), Box = (pr: { lead: string; tag?: JSX.Element }) => <span>{pr.lead}: {pr.tag} {pr.lead}!</span>, lead = signal('x');
    const r4 = env.mount(() => <Box lead={lead.get()} tag={<Tag />} />);
    expect([r4.container.querySelector('span')!.textContent, m2]).toEqual(['x: t x!', 1]);
    lead.set('y'); flush(); expect([r4.container.querySelector('span')!.textContent, m2]).toEqual(['y: t y!', 1]);

    m2 = 0;
    const Leaf = (pr: { n: string }) => (m2++, <b>{pr.n}</b>), Row = (pr: { left: unknown; right: unknown }) => <p>{pr.left as string}{pr.right as string}</p>;
    expect([env.mount(() => <Row left={() => <Leaf n="l" />} right={() => <Leaf n="r" />} />).container.querySelector('p')!.textContent, m2]).toEqual(['lr', 2]);

    m2 = 0;
    const on = signal(true), n = signal(1);
    const r6 = env.mount(() => <p>{on.get() ? snA() : snB()} n={n.get()}</p>);
    expect(m2).toBe(1); n.set(2); flush(); expect([m2, r6.container.querySelector('p')!.textContent]).toEqual([1, 'a n=2']);
    on.set(false); flush(); expect([m2, r6.container.querySelector('p')!.textContent]).toEqual([2, 'b n=2']);
  });

  it('handles unbound bindable A->B->A, select init_select, cssText-then-setProperty, and component effect deferral', async () => {
    let child!: { set(v: boolean): void; get(): boolean };
    const Check = (p: { checked?: boolean }) => ((child = bindable(p, 'checked', false)), <i>{String(child.get())}</i>);
    const parent = deep({ on: false }), rc = env.mount(() => <Check checked={parent.on} />);
    child.set(true); flush(); expect(rc.container.textContent).toBe('true');
    parent.on = true; flush(); parent.on = false; flush(); expect(rc.container.textContent).toBe('false');
    child.set(true); flush(); expect(rc.container.textContent).toBe('true');
    parent.on = true; parent.on = false; flush(); expect(rc.container.textContent).toBe('false');

    const settle = async () => { flush(); await Promise.resolve(); await Promise.resolve(); };
    const vEmpty = signal(''), opts1 = signal<string[]>([]);
    const r1 = env.mount(() => <select bind:value={vEmpty}><For each={opts1.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle(); opts1.set(['a', 'b']); await settle();
    expect([r1.container.querySelector('select')!.selectedIndex, vEmpty.get()]).toEqual([-1, '']);

    const vB = signal('b'), opts2 = signal(['a']);
    const r2 = env.mount(() => <select bind:value={vB}><For each={opts2.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle(); const sel = r2.container.querySelector('select')!; expect(sel.selectedIndex).toBe(-1);
    opts2.set(['a', 'b']); await settle(); expect([sel.value, vB.get()]).toEqual(['b', 'b']);

    const opts3 = signal(['a']), r3 = env.mount(() => <select value="b"><For each={opts3.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle(); opts3.set(['a', 'b']); await settle(); expect(r3.container.querySelector('select')!.value).toBe('b');

    const top = signal('1px'), c = signal('red');
    const setProperty = env.spyOn(CSSStyleDeclaration.prototype, 'setProperty'), texts = env.spyPropWrites(CSSStyleDeclaration.prototype, 'cssText');
    const rs = env.mount(() => <div><i style="color: blue" style:top={top.get()} /><b style={{ '--c': c.get(), width: '2px' }} /></div>);
    expect([texts, setProperty.mock.calls.length]).toEqual([['color: blue; top: 1px;', '--c: red; width: 2px;'], 0]);
    top.set('2px'); c.set('blue'); flush();
    expect([setProperty.mock.calls, texts.length, rs.container.querySelector('i')!.style.top]).toEqual([[['top', '2px', undefined], ['--c', 'blue', undefined]], 2, '2px']);

    const order: string[] = [];
    const act = (_: Element, n: string) => void order.push(`action ${n}`);
    const Child = (p: { n: string }) => (effect(() => void order.push(`child ${p.n}`)), <b use:act={p.n} />);
    const Parent = () => (effect(() => void order.push('parent')), onMount(() => void order.push('parent mount')), <div use:act={'parent-div'}><Child n="a" /><Child n="b" /></div>);
    env.mount(() => <Parent />); flush();
    expect(order).toEqual(['action parent-div', 'action a', 'child a', 'action b', 'child b', 'parent', 'parent mount']);

    order.length = 0;
    const data = signal(0), shown = signal(false);
    const Dialog = () => (effect(() => void order.push(`dialog ${data.get()}`)), <i />);
    const Page = () => (effect(() => void order.push(`page ${data.get()}`)), <div>{shown.get() ? <Dialog /> : null}</div>);
    env.mount(() => <Page />); flush(); shown.set(true); flush();
    order.length = 0; data.set(1); flush(); expect(order).toEqual(['dialog 1', 'page 1']);
  });
});

describe('createIcon', () => {
  const SampleIcon = createIcon({ name: 'check', aliases: ['done'], node: [['path', { d: 'M20 6 9 17l-5-5' }], ['circle', { cx: '12', cy: '12', r: '10' }]] });
  const SmallBoxIcon = createIcon({ name: 'dot', size: 16, node: [['circle', { cx: '8', cy: '8', r: '2' }]] });
  const attrNames = (el: Element) => [...el.attributes].map((a) => a.name);

  it('clones static defaults without renderEffect, applies overrides/a11y/events, and tracks reactive/deep/nullish props', () => {
    let rootOwner: Owner | null = null, svg!: SVGElement;
    env.root(() => { rootOwner = getOwner(); svg = SampleIcon({}) as SVGElement; });
    expect([svg.tagName.toLowerCase(), svg.namespaceURI, svg.children.length, svg.children[0]!.tagName.toLowerCase(), svg.children[0]!.getAttribute('d'), svg.children[1]!.getAttribute('r'), rootOwner!._first])
      .toEqual(['svg', 'http://www.w3.org/2000/svg', 2, 'path', 'M20 6 9 17l-5-5', '10', null]);
    expect(attrs(svg, ['xmlns', 'width', 'height', 'viewBox', 'fill', 'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin', 'class', 'aria-hidden'])).toEqual({
      xmlns: 'http://www.w3.org/2000/svg', width: '24', height: '24', viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
      'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', class: 'lucide lucide-check lucide-done lucide-icon', 'aria-hidden': 'true',
    });

    const clicked = vi.fn();
    const [first, second, third] = env.mount(() => (
      <div>
        <SampleIcon size={16} color="#f00" strokeWidth={1.5} absoluteStrokeWidth nonScalingStroke class="extra" fill="blue" aria-label="Confirmed" data-id="ok" onclick={clicked} />
        <SampleIcon aria-hidden={false} />
        <SmallBoxIcon size={8} strokeWidth={2} absoluteStrokeWidth />
      </div>
    )).container.querySelectorAll('svg');
    expect(attrs(first!, ['width', 'height', 'stroke', 'stroke-width', 'class', 'fill', 'aria-label', 'aria-hidden', 'data-id'])).toEqual({
      width: '16', height: '16', stroke: '#f00', 'stroke-width': '2.25', class: 'lucide lucide-check lucide-done lucide-icon extra',
      fill: 'blue', 'aria-label': 'Confirmed', 'aria-hidden': null, 'data-id': 'ok',
    });
    expect([...first!.children].map((c) => c.getAttribute('vector-effect'))).toEqual(['non-scaling-stroke', 'non-scaling-stroke']);
    first!.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicked).toHaveBeenCalledOnce();
    expect([second!.getAttribute('aria-hidden'), second!.children[0]!.hasAttribute('vector-effect')]).toEqual(['false', false]);
    expect(attrs(third!, ['viewBox', 'stroke-width'])).toEqual({ viewBox: '0 0 16 16', 'stroke-width': '4' });

    const size = signal(14), cls = signal<string | undefined>('a'), label = signal<string | undefined>(undefined), extra = signal<Record<string, unknown>>({ 'data-step': '1', fill: 'green' });
    const [reactiveSvg, spreadSvg] = env.mount(() => <div><SampleIcon size={size.get()} class={cls.get()} aria-label={label.get()} /><SampleIcon {...extra.get()} /></div>).container.querySelectorAll('svg');
    expect(attrs(reactiveSvg!, ['width', 'class', 'aria-hidden'])).toEqual({ width: '14', class: 'lucide lucide-check lucide-done lucide-icon a', 'aria-hidden': null });
    size.set(20); cls.set(undefined); label.set('Saved'); flush();
    expect(attrs(reactiveSvg!, ['width', 'class', 'aria-label'])).toEqual({ width: '20', class: 'lucide lucide-check lucide-done lucide-icon', 'aria-label': 'Saved' });
    expect(attrs(spreadSvg!, ['data-step', 'fill', 'aria-hidden'])).toEqual({ 'data-step': '1', fill: 'green', 'aria-hidden': 'true' });
    extra.set({ role: 'img' }); flush(); expect(attrs(spreadSvg!, ['data-step', 'fill', 'role', 'aria-hidden'])).toEqual({ 'data-step': null, fill: 'none', role: 'img', 'aria-hidden': null });
    extra.set({}); flush(); expect(attrs(spreadSvg!, ['role', 'aria-hidden'])).toEqual({ role: null, 'aria-hidden': 'true' });

    const sw = signal(1);
    let mSvg!: SVGElement;
    env.root(() => { mSvg = SampleIcon(mergeProps({ size: 18 }, () => ({ strokeWidth: sw.get() }))) as SVGElement; });
    expect(mSvg.getAttribute('stroke-width')).toBe('1'); sw.set(3); flush(); expect(mSvg.getAttribute('stroke-width')).toBe('3');

    const dp = deep<Record<string, unknown>>({ size: 16, role: 'img' });
    let deepSvg!: SVGElement;
    env.root(() => { deepSvg = SampleIcon(dp) as SVGElement; });
    expect(attrs(deepSvg, ['width', 'role', 'aria-hidden'])).toEqual({ width: '16', role: 'img', 'aria-hidden': null });
    dp.size = 32; dp.fill = 'orange'; delete dp.role; flush();
    expect(attrs(deepSvg, ['width', 'fill', 'role', 'aria-hidden'])).toEqual({ width: '32', fill: 'orange', role: null, 'aria-hidden': 'true' });

    let staticOrder!: SVGElement, reactiveOrder!: SVGElement;
    env.root(() => {
      staticOrder = SampleIcon({ role: 'img', 'aria-hidden': false }) as SVGElement;
      reactiveOrder = SampleIcon({ get role() { return 'img'; }, 'aria-hidden': 'true' }) as SVGElement;
    });
    expect(attrNames(staticOrder).indexOf('role')).toBeLessThan(attrNames(staticOrder).indexOf('aria-hidden'));
    expect(staticOrder.getAttribute('aria-hidden')).toBe('false');
    expect(attrNames(reactiveOrder).indexOf('role')).toBeLessThan(attrNames(reactiveOrder).indexOf('aria-hidden'));
    expect(reactiveOrder.getAttribute('aria-hidden')).toBe('true');

    const overrides = signal<Record<string, unknown>>({ fill: null, viewBox: undefined, 'stroke-width': null }), focused = vi.fn();
    const rNull = env.mount(() => <div><SampleIcon {...overrides.get()} /><SampleIcon fill={undefined} viewBox={null} onfocus={focused} width={12} height={18} size={20} /></div>);
    const [reactNull, staticNull] = rNull.container.querySelectorAll('svg');
    expect(attrs(reactNull!, ['fill', 'viewBox', 'stroke-width'])).toEqual({ fill: null, viewBox: null, 'stroke-width': null });
    overrides.set({}); flush(); expect(attrs(reactNull!, ['fill', 'viewBox', 'stroke-width'])).toEqual({ fill: 'none', viewBox: '0 0 24 24', 'stroke-width': '2' });
    expect(attrs(staticNull!, ['fill', 'viewBox', 'width', 'height'])).toEqual({ fill: null, viewBox: null, width: '12', height: '18' });
    staticNull!.dispatchEvent(new FocusEvent('focus')); expect(focused).toHaveBeenCalledTimes(1);
    rNull.unmount(); staticNull!.dispatchEvent(new FocusEvent('focus')); expect(focused).toHaveBeenCalledTimes(1);
  });
});
