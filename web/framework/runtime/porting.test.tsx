// @vitest-environment happy-dom
// Regressions the ports found: each test is the smallest repro of a difference from Svelte that a screen hit.
import { describe, expect, it, vi } from 'vitest';
import { bindable, createUniqueId, deep, effect, flush, For, onMount, Show, signal } from 'fw';
import { expectSameNodes, html, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('conditionals, creation order & document-order updates', () => {
  it('builds conditional/Show/snippet branches once per flip', () => {
    let made = 0;
    const Leaf = () => (made++, <b>leaf</b>);
    const Box = (p: { children?: JSX.Element }) => <div>{p.children}</div>;
    const on = signal(false);

    const r1 = env.mount(() => <Box>{on.get() ? <Leaf /> : null}</Box>);
    expect(made).toBe(0);
    on.set(true); flush();
    expect([made, html(r1.container)]).toEqual([1, '<div><b>leaf</b></div>']);
    on.set(false); flush();
    on.set(true); flush();
    expect(made).toBe(2);

    made = 0;
    on.set(false);
    env.mount(() => <Box><Show when={on.get()}><Leaf /></Show></Box>);
    on.set(true); flush();
    expect(made).toBe(1);

    made = 0;
    on.set(false);
    const body = () => <>{on.get() ? <Leaf /> : null}</>;
    const Panel = (p: { body: () => JSX.Element }) => <section>{p.body()}</section>;
    env.mount(() => <div>{body()}<Panel body={body} /></div>);
    on.set(true); flush();
    expect(made).toBe(2);
  });

  it('creates branches in Svelte document order, re-creates them in document order, and settles branches before their effects', () => {
    const order: string[] = [];
    const ids: string[] = [];
    const A = (p: { n: string; children?: JSX.Element }) => (order.push(p.n), ids.push(createUniqueId()), <i>{p.children}</i>);
    const c = signal(true);
    env.mount(() => <A n="page">{c.get() ? <A n="cond" /> : null}<A n="static" /></A>);
    expect(order).toEqual(['page', 'cond', 'static']);
    const num = (id: string) => Number(id.slice(1));
    expect(num(ids[1]!)).toBe(num(ids[0]!) + 1);
    expect(num(ids[2]!)).toBe(num(ids[0]!) + 2);

    order.length = 0;
    const Panel = (p: { children?: JSX.Element }) => <section>{p.children}</section>;
    const Page = (p: { children?: JSX.Element }) => <main>{p.children}</main>;
    const data = signal(false);
    env.mount(() => (
      <Page>
        {data.get() ? <A n="callout" /> : null}
        <Panel>{data.get() ? <A n="curves" /> : null}</Panel>
        <Panel>{data.get() ? <A n="matrix" /> : null}</Panel>
      </Page>
    ));
    data.set(true); flush();
    expect(order).toEqual(['callout', 'curves', 'matrix']);

    const short = signal<{ scratch: boolean } | null>({ scratch: true });
    const Box = (p: { children?: JSX.Element }) => <div>{p.children}</div>;
    const r = env.mount(() => <Box>{short.get() ? <span>{short.get()!.scratch ? 'short' : 'warmup'}</span> : null}<i /></Box>);
    expect(r.container.textContent).toBe('short');
    short.set(null);
    expect(() => flush()).not.toThrow();
    expect(r.container.textContent).toBe('');
    short.set({ scratch: false }); flush();
    expect(r.container.textContent).toBe('warmup');
  });
});

describe('text runs', () => {
  it('cleans up late fragment-run splits, preserves prior split parts (single, nested arrays, nested snippets), and moves with For rows', () => {
    // Late split in Show leaves nothing behind on hide/re-show.
    const v = signal<JSX.Element>('text');
    const shown = signal(true);
    const r1 = env.mount(() => <div><Show when={shown.get()}><>start {v.get()} end</></Show><i>last</i></div>);
    const d1 = r1.container.querySelector('div')!;
    expect(d1.textContent).toBe('start text endlast');
    const bold = document.createElement('b');
    bold.textContent = 'bold';
    v.set(bold); flush();
    expect(html(d1)).toBe('start <b>bold</b> end<i>last</i>');
    shown.set(false); flush(); expect(html(d1)).toBe('<i>last</i>');
    shown.set(true); flush(); expect(d1.textContent).toBe('start bold endlast');
    v.set('plain'); flush(); expect(d1.textContent).toBe('start plain endlast');
    shown.set(false); flush(); expect(html(d1)).toBe('<i>last</i>');

    // Later split keeps earlier split button, nested array snippets, and snippet-returning-snippet nodes intact.
    const a = signal<JSX.Element>('a'), b = signal<JSX.Element>('b');
    const made: string[] = [];
    const button = () => (made.push('button'), <button>btn</button>);
    const em = () => (made.push('em'), <em>em</em>);
    const Frag = () => <>start {a.get()} mid {b.get()} end</>;
    const r2 = env.mount(() => <div><Frag /></div>);
    const d2 = r2.container.querySelector('div')!;
    a.set(() => button); flush();
    const btn = d2.querySelector('button')!;
    btn.dataset.state = 'pressed';
    const mkI = () => Object.assign(document.createElement('i'), { textContent: 'i' });
    b.set(mkI()); flush();
    expect(d2.textContent).toBe('start btn mid i end');
    expect(d2.querySelector('button')).toBe(btn);
    expect(btn.dataset.state).toBe('pressed');
    expect(made).toEqual(['button']);
    b.set('plain'); flush();
    expect(d2.querySelector('button')).toBe(btn);
    expect(made).toEqual(['button']);

    // Nested array of snippets of varying lengths.
    made.length = 0;
    a.set([button, [' and ', em]] as unknown as JSX.Element); flush();
    expect(d2.textContent).toBe('start btn and em mid plain end');
    const btn2 = d2.querySelector('button')!, em2 = d2.querySelector('em')!;
    b.set(mkI()); flush();
    expect(d2.querySelector('button')).toBe(btn2);
    expect(d2.querySelector('em')).toBe(em2);
    expect(made).toEqual(['button', 'em']);
    a.set([em, button, button] as unknown as JSX.Element); flush();
    expect(d2.textContent).toBe('start embtnbtn mid i end');
    expect(made).toEqual(['button', 'em', 'em', 'button', 'button']);
    const buttons = [...d2.querySelectorAll('button')];
    b.set('plain'); flush();
    expectSameNodes([...d2.querySelectorAll('button')], buttons);
    expect(made).toHaveLength(5);
    a.set([] as unknown as JSX.Element); flush();
    expect(d2.textContent).toBe('start  mid plain end');

    // Snippet returning nested array of snippets.
    let innerMade = 0;
    const inner = () => (innerMade++, <input />);
    const outer = () => [[inner]] as unknown as JSX.Element;
    a.set([outer] as unknown as JSX.Element); flush();
    const inp = d2.querySelector('input')!;
    inp.value = 'typed';
    b.set(mkI()); flush();
    expect(d2.querySelector('input')).toBe(inp);
    expect(inp.value).toBe('typed');
    expect(innerMade).toBe(1);
    a.set('gone'); flush();
    expect(d2.querySelector('input')).toBeNull();
    expect(d2.textContent).toBe('start gone mid i end');

    // Late split in a For row moves with its row.
    const rows = signal(['x', 'y', 'z']), rv = signal<JSX.Element>('t');
    const r3 = env.mount(() => <p><For each={rows.get()}>{(r) => <>{r()}:{rv.get()};</>}</For></p>);
    const p = r3.container.querySelector('p')!;
    expect(p.textContent).toBe('x:t;y:t;z:t;');
    const snip = () => <b>B</b>;
    rv.set(() => snip); flush(); expect(p.textContent).toBe('x:B;y:B;z:B;');
    rows.set(['z', 'x', 'y']); flush(); expect(p.textContent).toBe('z:B;x:B;y:B;');
    rows.set([]); flush(); expect(p.textContent).toBe('');
  });

  it("keeps a split part's outro in the DOM with the run's text until it ends", async () => {
    const ends: string[] = [];
    const slow = (node: Element) => {
      node.addEventListener('outroend', () => ends.push('out'));
      return { duration: 10, css: (t: number) => `opacity: ${t}` };
    };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const Frag = (p: { label: () => any }) => <>start {p.label()} end</>;
    const shown = signal(true);
    const { container } = env.mount(() => (
      <div><Show when={shown.get()}><Frag label={() => <b out:slow={{}}>bold</b>} /></Show></div>
    ));
    const div = container.querySelector('div')!;
    expect(html(div)).toBe('start <b>bold</b> end');
    shown.set(false); flush();
    expect(div.querySelector('b')?.inert).toBe(true);
    expect(div.textContent).toBe('start bold end');
    await vi.waitFor(() => expect(ends).toEqual(['out']), { timeout: 3000, interval: 10 });
    expect(html(div)).toBe('');
  });

  it('keeps static text between blocks, splits runs on snippets/unknown parts, and treats snippet ternaries as blocks', () => {
    const a = signal(true), b = signal(true), c = signal('c');
    const r1 = env.mount(() => <p>{a.get() ? <b /> : null}{' '}{b.get() ? <i /> : null}{' '}{c.get()}</p>);
    const p1 = r1.container.querySelector('p')!;
    expect(html(p1)).toBe('<b></b> <i></i> c');
    c.set('d'); a.set(false); flush();
    expect(html(p1)).toBe(' <i></i> d');

    let made = 0;
    const sa = () => (made++, <b>a</b>);
    const sb = () => (made++, <i>b</i>);
    const r2 = env.mount(() => <p>{sa()}{sb()}</p>);
    expect([made, html(r2.container.querySelector('p')!)]).toEqual([2, '<b>a</b><i>b</i>']);

    made = 0;
    const link = () => (made++, <a>run</a>);
    const x = signal('7m');
    const r3 = env.mount(() => <span>{' '}{link()} ({x.get()}) and</span>);
    const span = r3.container.querySelector('span')!;
    const texts = [...span.childNodes].filter((n) => n.nodeType === 3 && (n as Text).data !== '').map((n) => (n as Text).data);
    expect([texts, made]).toEqual([[' ', ' (7m) and'], 1]);
    const tail = [...span.childNodes].find((n) => n.nodeType === 3 && (n as Text).data === ' (7m) and');
    x.set('8m'); flush();
    expect([tail!.textContent, made]).toEqual([' (8m) and', 1]);

    made = 0;
    const Tag = () => (made++, <b>t</b>);
    const Box = (p: { lead: string; tag?: JSX.Element }) => <span>{p.lead}: {p.tag} {p.lead}!</span>;
    const lead = signal('x');
    const r4 = env.mount(() => <Box lead={lead.get()} tag={<Tag />} />);
    expect([r4.container.querySelector('span')!.textContent, made]).toEqual(['x: t x!', 1]);
    lead.set('y'); flush();
    expect([r4.container.querySelector('span')!.textContent, made]).toEqual(['y: t y!', 1]);

    made = 0;
    const Leaf = (p: { n: string }) => (made++, <b>{p.n}</b>);
    const Row = (p: { left: unknown; right: unknown }) => <p>{p.left as string}{p.right as string}</p>;
    const r5 = env.mount(() => <Row left={() => <Leaf n="l" />} right={() => <Leaf n="r" />} />);
    expect([made, r5.container.querySelector('p')!.textContent]).toEqual([2, 'lr']);

    made = 0;
    const on = signal(true), n = signal(1);
    const r6 = env.mount(() => <p>{on.get() ? sa() : sb()} n={n.get()}</p>);
    expect(made).toBe(1);
    n.set(2); flush();
    expect([made, r6.container.querySelector('p')!.textContent]).toEqual([1, 'a n=2']);
    on.set(false); flush();
    expect([made, r6.container.querySelector('p')!.textContent]).toEqual([2, 'b n=2']);
  });
});

describe('bindable, select init_select, styles & effect ordering', () => {
  it('unbound bindable: parent wins on any change, including A -> B -> A', () => {
    let child!: { set(v: boolean): void; get(): boolean };
    const Check = (p: { checked?: boolean }) => {
      child = bindable(p, 'checked', false);
      return <i>{String(child.get())}</i>;
    };
    const parent = deep({ on: false });
    const { container } = env.mount(() => <Check checked={parent.on} />);
    child.set(true); flush(); expect(container.textContent).toBe('true');
    parent.on = true; flush();
    parent.on = false; flush(); expect(container.textContent).toBe('false');
    child.set(true); flush(); expect(container.textContent).toBe('true');
    parent.on = true; parent.on = false; flush(); expect(container.textContent).toBe('false');
  });

  it('select bindings and one-way value re-select when options arrive (Svelte init_select)', async () => {
    const settle = async () => { flush(); await Promise.resolve(); await Promise.resolve(); };
    const vEmpty = signal('');
    const opts1 = signal<string[]>([]);
    const r1 = env.mount(() => <select bind:value={vEmpty}><For each={opts1.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle();
    opts1.set(['a', 'b']); await settle();
    expect([r1.container.querySelector('select')!.selectedIndex, vEmpty.get()]).toEqual([-1, '']);

    const vB = signal('b');
    const opts2 = signal(['a']);
    const r2 = env.mount(() => <select bind:value={vB}><For each={opts2.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle();
    const sel = r2.container.querySelector('select')!;
    expect(sel.selectedIndex).toBe(-1);
    opts2.set(['a', 'b']); await settle();
    expect([sel.value, vB.get()]).toEqual(['b', 'b']);

    const opts3 = signal(['a']);
    const r3 = env.mount(() => <select value="b"><For each={opts3.get()}>{(o) => <option value={o()}>{o()}</option>}</For></select>);
    await settle();
    opts3.set(['a', 'b']); await settle();
    expect(r3.container.querySelector('select')!.value).toBe('b');
  });

  it('writes styles via cssText first, then setProperty for directive/object changes', () => {
    const top = signal('1px'), c = signal('red');
    const setProperty = env.spyOn(CSSStyleDeclaration.prototype, 'setProperty');
    const texts = env.spyPropWrites(CSSStyleDeclaration.prototype, 'cssText');
    const { container } = env.mount(() => (
      <div>
        <i style="color: blue" style:top={top.get()} />
        <b style={{ '--c': c.get(), width: '2px' }} />
      </div>
    ));
    expect(texts).toEqual(['color: blue; top: 1px;', '--c: red; width: 2px;']);
    expect(setProperty).not.toHaveBeenCalled();
    top.set('2px'); c.set('blue'); flush();
    expect(setProperty.mock.calls).toEqual([['top', '2px', undefined], ['--c', 'blue', undefined]]);
    expect(texts).toHaveLength(2);
    expect(container.querySelector('i')!.style.top).toBe('2px');
  });

  it('defers component effects after children/actions and runs late branch effects in tree order', () => {
    const order: string[] = [];
    const act = (_: Element, n: string) => void order.push(`action ${n}`);
    const Child = (p: { n: string }) => (effect(() => void order.push(`child ${p.n}`)), <b use:act={p.n} />);
    const Parent = () => {
      effect(() => void order.push('parent'));
      onMount(() => void order.push('parent mount'));
      return <div use:act={'parent-div'}><Child n="a" /><Child n="b" /></div>;
    };
    env.mount(() => <Parent />);
    flush();
    expect(order).toEqual(['action parent-div', 'action a', 'child a', 'action b', 'child b', 'parent', 'parent mount']);

    order.length = 0;
    const data = signal(0), shown = signal(false);
    const Dialog = () => (effect(() => void order.push(`dialog ${data.get()}`)), <i />);
    const Page = () => (effect(() => void order.push(`page ${data.get()}`)), <div>{shown.get() ? <Dialog /> : null}</div>);
    env.mount(() => <Page />);
    flush();
    shown.set(true); flush();
    order.length = 0;
    data.set(1); flush();
    expect(order).toEqual(['dialog 1', 'page 1']);
  });
});
