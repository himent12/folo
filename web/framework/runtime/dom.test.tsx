// @vitest-environment happy-dom
// DOM, attributes, classes, styles, spreads, delegated events, SVG, and text run tests.
import { describe, expect, it, vi } from 'vitest';
import { Dynamic, effect, flush, For, mergeProps, onCleanup, signal, splitProps, type Signal } from 'fw';
import { bindStyle, className, setAttribute, spread } from 'fw/internal';
import { setStyle, toClass } from './attrs';
import { insert, render as rawRender, run } from './dom';
import { delegateEvents, delegateRoot, setDelegated } from './events';
import { expectSameNodes, html, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('templates, text runs & insert', () => {
  it('renders static HTML, reactive text, JSX whitespace, entities, fragments, and dynamic arrays', () => {
    const n = signal(1);
    const r1 = env.mount(() => <p class="a">Count: {n.get()} items</p>);
    expect(html(r1.container)).toBe('<p class="a">Count: 1 items</p>');
    const textNode = r1.container.querySelector('p')!.childNodes[1];
    n.set(2); flush();
    expect([r1.container.textContent, r1.container.querySelector('p')!.childNodes[1]]).toEqual(['Count: 2 items', textNode]);

    const r2 = env.mount(() => <div><b>a</b> <i>b</i>{'\n'}<u>c</u>{' '}text   spaced</div>);
    expect(r2.container.firstElementChild!.innerHTML).toBe('<b>a</b> <i>b</i>\n<u>c</u> text   spaced');

    const r3 = env.mount(() => <p title="a &amp; b">x&nbsp;y &lt; z</p>);
    expect([r3.container.querySelector('p')!.title, r3.container.querySelector('p')!.textContent]).toEqual(['a & b', 'x\u00a0y < z']);

    const m = signal(1), Pair = (p: { n: number }) => <><i>{p.n}</i>{p.n + 1}</>;
    const r4 = env.mount(() => <div><Pair n={m.get()} /></div>), iEl = r4.container.querySelector('i');
    m.set(5); flush();
    expect([html(r4.container.firstElementChild!), r4.container.querySelector('i')]).toEqual(['<i>5</i>6', iEl]);

    const v = signal<unknown>('x');
    const div = env.mount(() => <div><span>a</span>{v.get() as JSX.Element}<span>b</span></div>).container.firstElementChild!;
    for (const [value, expected] of [
      [null, '<span>a</span><span>b</span>'], [['p', 'q'], '<span>a</span>pq<span>b</span>'],
      [document.createElement('hr'), '<span>a</span><hr><span>b</span>'], [false, '<span>a</span><span>b</span>'], [7, '<span>a</span>7<span>b</span>'],
    ] as [unknown, string][]) { v.set(value); flush(); expect(html(div)).toBe(expected); }
  });

  it('respects markers, detached markers, DocumentFragment arrays, single-read indices, and detached For tails', () => {
    const parent = document.createElement('div'), lead = document.createElement('i'), marker = document.createComment('end');
    parent.append(lead, marker);
    const n1 = Object.assign(document.createElement('span'), { textContent: 'x' });
    const n2 = Object.assign(document.createElement('b'), { textContent: 'y' });
    insert(parent, n1, marker, null); expectSameNodes([...parent.childNodes], [lead, n1, marker]);
    insert(parent, n2, marker, n1); expectSameNodes([...parent.childNodes], [lead, n2, marker]);

    const host = document.createElement('div'), m = host.appendChild(document.createComment('end'));
    const val = signal<Node | string | null>(document.createElement('span'));
    env.root(() => insert(host, () => val.get(), m)); flush();
    host.querySelector('span')!.remove(); document.createElement('div').appendChild(m);
    val.set('replacement'); flush(); expect(host.textContent).toBe('replacement');
    m.remove(); val.set(null); expect(() => flush()).not.toThrow();

    const frag = (s: string) => { const f = document.createDocumentFragment(); f.appendChild(document.createTextNode(s)); return f; };
    const items = signal<unknown[]>([frag('old')]);
    const el = env.mount(() => <div>{items.get() as JSX.Element}</div>).container.firstElementChild!;
    expect(el.textContent).toBe('old');
    items.set([frag('new')]); flush(); expect(el.textContent).toBe('new');
    let reads = 0;
    const oneShot: unknown[] = [];
    Object.defineProperty(oneShot, 0, { enumerable: true, get: () => (++reads === 1 ? document.createTextNode('once') : 'twice') });
    oneShot.length = 1; items.set(oneShot); flush();
    expect([reads, el.textContent]).toEqual([1, 'once']);

    const list = signal(['a', 'b']);
    const d = env.mount(() => <div><For each={list.get()} key={(x) => x}>{(item) => <span>{item()}</span>}</For><p class="after">tail</p></div>).container.querySelector('div')!;
    flush(); d.querySelectorAll('span')[1]!.remove();
    list.set(['a', 'b', 'c']); flush(); expect([...d.children].map((c) => c.textContent)).toEqual(['a', 'c', 'tail']);
    d.querySelectorAll('span')[0]!.remove(); list.set(['c', 'b', 'a']); expect(() => flush()).not.toThrow();
    expect(d.lastElementChild?.className).toBe('after');
  });

  it('renders text runs as one node and splits cleanly on non-text parts', () => {
    const a = signal(1), b = signal(60);
    const p = env.mount(() => <p>Epoch {a.get()}/{b.get()}</p>).container.querySelector('p')!;
    const first = p.firstChild;
    expect([p.childNodes.length, p.textContent]).toEqual([1, 'Epoch 1/60']);
    a.set(2); flush(); expect([p.textContent, p.childNodes.length, p.firstChild]).toEqual(['Epoch 2/60', 1, first]);

    let made = 0;
    const label = signal('L'), withIcon = signal(false), Icon = () => (made++, <svg />);
    const btn = env.mount(() => <button>{withIcon.get() ? <Icon /> : null}{label.get()}</button>).container.querySelector('button')!;
    withIcon.set(true); flush(); expect(btn.querySelector('svg')).not.toBeNull();
    label.set('M'); flush(); expect([btn.textContent, made, btn.firstChild]).toEqual(['M', 1, btn.querySelector('svg')]);

    const active = signal(true), badge = () => Object.assign(document.createElement('strong'), { textContent: 'live' });
    const r = env.mount(() => {
      const host = document.createElement('p');
      run(host.appendChild(document.createTextNode('')), [() => (active.get() ? 'on' : 'off'), ': ', () => (active.get() ? badge() : 'idle')]);
      return host;
    });
    flush(); expect([r.container.textContent, r.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
    active.set(false); flush(); expect([r.container.textContent, r.container.querySelector('strong')]).toEqual(['off: idle', null]);
    active.set(true); flush(); expect([r.container.textContent, r.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
  });
});

describe('attributes, classes, styles & spreads', () => {
  it('handles attributes, properties, class/clsx/class: directives, and empty-string keys', () => {
    const v = signal<boolean | undefined>(false);
    const { container } = env.mount(() => (
      <div>
        <button aria-expanded={v.get()} disabled={v.get()} title={v.get() ? 'on' : undefined} tabindex={v.get() ? 0 : -1} />
        <input class="sc" spellcheck={false} aria-hidden={true} disabled={false} />
        <input class="ind" type="checkbox" indeterminate={true} checked={true} defaultValue="dv" />
        <video muted />
      </div>
    ));
    const b = container.querySelector('button')!, sc = container.querySelector<HTMLInputElement>('.sc')!, ind = container.querySelector<HTMLInputElement>('.ind')!;
    expect([b.getAttribute('aria-expanded'), b.disabled, b.hasAttribute('title'), b.getAttribute('tabindex')]).toEqual(['false', false, false, '-1']);
    v.set(true); flush(); expect([b.getAttribute('aria-expanded'), b.disabled, b.title, b.getAttribute('tabindex')]).toEqual(['true', true, 'on', '0']);
    v.set(undefined); flush(); expect(b.hasAttribute('aria-expanded')).toBe(false);
    expect([sc.getAttribute('spellcheck'), sc.getAttribute('aria-hidden'), sc.hasAttribute('disabled'), ind.indeterminate, ind.checked, ind.defaultValue, ind.hasAttribute('defaultvalue'), container.querySelector('video')!.muted])
      .toEqual(['false', 'true', false, true, true, 'dv', false, true]);

    const on = signal(false), k = signal<string | string[]>('a b');
    const rCls = env.mount(() => <div><span class="s" class:on={on.get()} /><i class={k.get()} class:on={on.get()} /></div>);
    const [s, i] = [rCls.container.querySelector('span')!, rCls.container.querySelector('i')!];
    on.set(true); flush(); k.set(['c', 'd']); flush();
    expect([s.className, i.className]).toEqual(['s on', 'c d on']);

    const dirs = signal<Record<string, unknown> | undefined>({ active: false, extra: true }), el = document.createElement('div');
    env.root(() => className(el, () => 'base active', 'fw-s', () => dirs.get() as Record<string, unknown>));
    expect([el.classList.contains('base'), el.classList.contains('active'), el.classList.contains('extra')]).toEqual([true, false, true]);
    dirs.set({}); flush(); expect([el.classList.contains('active'), el.classList.contains('extra'), el.classList.contains('fw-s')]).toEqual([true, false, true]);
    dirs.set(undefined); flush(); expect(el.classList.contains('active')).toBe(true);
    expect([toClass('alpha beta', undefined, { '': false, alpha: false }), toClass('alpha', 'fw-s', { '': true })]).toEqual(['beta', 'alpha fw-s']);
  });

  it('handles style strings/objects/directives, nullish/0/empty values, !important, and shorthand/longhand cascade', () => {
    const top = signal<string | number | undefined | null>(3), c = signal('red'), width = signal<string | undefined>('12px');
    const objActive = signal(true), padVal = signal<string | undefined>('12px');
    const { container } = env.mount(() => (
      <div>
        <p style="color: blue" style:top={top.get() === undefined ? undefined : `${top.get()}px`} />
        <i style={{ color: c.get(), '--x': '2px', top: '9px' }} style:top={top.get() === 3 ? '2px' : '5px'} />
        <span class="s1" style:top={top.get() === 3 ? undefined : top.get()} style:width={width.get()} />
        <span class="s2" style:color="red" style:opacity={0} style:margin="" />
        <div class="box" style={objActive.get() ? { color: 'red', paddingLeft: padVal.get() } : ''} />
      </div>
    ));
    const p = container.querySelector('p')!, i = container.querySelector('i')!, s1 = container.querySelector<HTMLElement>('.s1')!, s2 = container.querySelector<HTMLElement>('.s2')!, box = container.querySelector<HTMLElement>('.box')!;
    expect([p.style.color, p.style.top, i.style.getPropertyValue('--x'), i.style.top, s2.style.opacity, s2.style.margin]).toEqual(['blue', '3px', '2px', '2px', '0', '']);
    top.set(0); c.set('blue'); width.set(''); padVal.set(''); flush();
    expect([i.style.color, i.style.top, s1.style.top, s1.style.width, box.style.paddingLeft]).toEqual(['blue', '5px', '0px', '', '']);
    top.set(undefined); objActive.set(false); flush();
    expect([p.style.top, s1.style.top, box.style.color]).toEqual(['', '', '']);

    const existing = document.createElement('div'); existing.setAttribute('style', 'color: red');
    setStyle(existing, undefined, undefined, undefined); expect(existing.hasAttribute('style')).toBe(false);

    const active = signal(true), imp = signal<Record<string, string | null>>({ color: 'blue', 'margin-left': '2px' }), normal = signal<Record<string, string>>({ margin: '10px' });
    const impEl = document.createElement('div');
    env.root(() => bindStyle(impEl, () => (active.get() ? { color: 'red', paddingLeft: '6px' } : ''), () => normal.get(), () => imp.get()));
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.getPropertyValue('margin-left')]).toEqual(['blue', 'important', '2px']);
    active.set(false); flush(); expect([impEl.style.paddingLeft, impEl.style.getPropertyValue('color')]).toEqual(['', 'blue']);
    active.set(true); normal.set({ margin: '20px' }); imp.set({ color: null, 'margin-left': null }); flush();
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.getPropertyValue('margin-top'), impEl.style.getPropertyValue('margin-left')]).toEqual(['red', '', '20px', '20px']);

    const obj = signal<Record<string, string | null>>({ margin: '10px', marginLeft: '2px' });
    const elA = env.mount(() => <div style={obj.get()} />).container.firstElementChild as HTMLDivElement;
    obj.set({ margin: '20px', marginLeft: null }); flush();
    expect([elA.style.marginTop, elA.style.marginLeft]).toEqual(['20px', '']);
  });

  it('handles reactive spreads, listeners, camelCase events, xlink, typed options, class/boolean cleanup, and className write avoidance', () => {
    const extra = signal<Record<string, unknown>>({ title: 'a', 'data-x': 1 }), click = vi.fn();
    const b = env.mount(() => <button class="base" {...extra.get()} onclick={click} />).container.querySelector('button')!;
    expect([b.title, b.getAttribute('data-x'), b.className]).toEqual(['a', '1', 'base']);
    extra.set({ class: 'other', 'aria-label': 'L' }); flush();
    expect([b.hasAttribute('title'), b.getAttribute('aria-label')]).toEqual([false, 'L']);
    b.click(); expect(click).toHaveBeenCalledOnce();

    const h1 = vi.fn(), h2 = vi.fn(), fp = signal<Record<string, unknown>>({ onfocus: h1, title: 'one' });
    const rIn = env.mount(() => <input {...fp.get()} />), input = rIn.container.querySelector('input')!;
    input.dispatchEvent(new FocusEvent('focus'));
    fp.set({ onfocus: h2, title: 'two' }); flush(); input.dispatchEvent(new FocusEvent('focus'));
    fp.set({ title: 'three' }); flush(); input.dispatchEvent(new FocusEvent('focus'));
    expect([h1.mock.calls.length, h2.mock.calls.length, input.title]).toEqual([1, 1, 'three']);

    const clicks: string[] = [], custom: string[] = [];
    const evProps = signal<Record<string, unknown>>({ onclick: () => clicks.push('lower'), onValueChanged: () => custom.push('changed') });
    const rEv = env.mount(() => <button {...evProps.get()}>go</button>), evBtn = rEv.container.querySelector('button')!;
    evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); evBtn.dispatchEvent(new CustomEvent('ValueChanged'));
    evProps.set({ onClick: () => clicks.push('camel') }); flush(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect([clicks, custom]).toEqual([['lower', 'camel'], ['changed']]);
    rEv.unmount(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicks).toHaveLength(2);

    const XLINK_NS = 'http://www.w3.org/1999/xlink', xp = signal<Record<string, unknown>>({ 'xlink:href': '#icon-b' });
    const useEl = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    env.root(() => spread(useEl, () => xp.get()));
    expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-b');
    xp.set({}); flush(); expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);
    setAttribute(useEl, 'xlink:href', '#icon-a'); expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-a');
    setAttribute(useEl, 'xlink:href', null); expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);

    // No className rewrite on unrelated/directive updates; dropped class: & booleans cleaned.
    const tSig = signal('a'), onSig = signal(true), sEl = document.createElement('div');
    const writes = env.spyPropWrites(sEl, 'className', Element.prototype);
    env.root(() => spread(sEl, () => ({ class: 'base', title: tSig.get() }), 'fw-test', () => ({ on: onSig.get() })));
    flush(); const initWrites = writes.length;
    tSig.set('b'); onSig.set(false); flush();
    expect([sEl.getAttribute('title'), sEl.classList.contains('on'), writes.length]).toEqual(['b', false, initWrites]);

    const chkIn = Object.assign(document.createElement('input'), { type: 'checkbox' });
    const pSig = signal<Record<string, unknown>>({ class: 'base active', indeterminate: true, disabled: true });
    const dSig = signal<Record<string, unknown> | undefined>({ active: true, extra: true });
    env.root(() => spread(chkIn, () => pSig.get(), 'fw-s', () => dSig.get()));
    flush(); dSig.set({}); pSig.set({ class: 'base active' }); flush();
    expect([chkIn.indeterminate, chkIn.disabled, chkIn.classList.contains('extra'), chkIn.classList.contains('active'), chkIn.classList.contains('fw-s')]).toEqual([false, false, false, true, true]);

    const one = signal<number>(1), many = signal<number[]>([1]), optExtra = { title: 'opt' };
    const rOpt = env.mount(() => (
      <div>
        <select bind:value={one}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select>
        <select multiple bind:value={many}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select>
      </div>
    ));
    flush();
    const [bound, multi] = rOpt.container.querySelectorAll('select');
    expect([bound!.selectedIndex, [...multi!.options].map((o) => o.selected)]).toEqual([1, [false, true]]);
    bound!.selectedIndex = 0; bound!.dispatchEvent(new Event('change')); expect(one.get()).toBe(0);
  });
});

describe('events, SVG, components & multi-root delegation', () => {
  it('handles delegated, direct, capture, SVG namespace, components, Dynamic, memoized props, and disposal', () => {
    const log: string[] = [], scroll = vi.fn(), capture = vi.fn(), late = vi.fn(), h = signal<() => void>(() => {});
    const Btn = (p: { onclick: () => void }) => <button class="late" onclick={p.onclick} />;
    const { container, unmount } = env.mount(() => (
      <div onscroll={scroll} onclickcapture={capture} onclick={(e) => log.push(`div ${(e.currentTarget as Element).tagName}`)}>
        <button class="inner" onclick={(e) => log.push(`button ${(e.currentTarget as Element).tagName}`)}><span>x</span></button>
        <a onclick={(e) => { log.push('a'); e.stopPropagation(); }}>y</a>
        <Btn onclick={h.get()} />
      </div>
    ));
    container.querySelector('span')!.click(); container.querySelector('a')!.click();
    expect([log, capture.mock.calls.length]).toEqual([['button BUTTON', 'div DIV', 'a'], 2]);
    const div = container.firstElementChild!; div.dispatchEvent(new Event('scroll')); expect(scroll).toHaveBeenCalledOnce();
    h.set(() => late); flush(); container.querySelector<HTMLButtonElement>('.late')!.click(); expect(late).toHaveBeenCalledOnce();
    unmount(); div.dispatchEvent(new Event('scroll')); expect(scroll).toHaveBeenCalledOnce();

    const show = signal(true), Part = () => <circle r="2" />, NS = 'http://www.w3.org/2000/svg';
    const svg = env.mount(() => <svg width={10} viewBox="0 0 10 10">{show.get() ? <path d="M0 0" class="l" /> : <line x1="1" />}<Part /></svg>).container.querySelector('svg')!;
    expect([svg.namespaceURI, svg.querySelector('path')!.namespaceURI, svg.querySelector('circle')!.namespaceURI]).toEqual([NS, NS, NS]);
    show.set(false); flush(); expect(svg.querySelector('line')!.namespaceURI).toBe(NS);

    const v = signal(1), [mine, rest] = splitProps(mergeProps({ get a() { return v.get(); }, b: 2 }, { c: 3 }), ['a']);
    v.set(5); expect([mine.a, Object.keys(rest).sort()]).toEqual([5, ['b', 'c']]);

    const open = signal(false), Toggle = (p: { open: boolean }) => <button onclick={() => (p.open = !p.open)}>{String(p.open)}</button>;
    const rToggle = env.mount(() => <Toggle bind:open={open} />);
    rToggle.container.querySelector('button')!.click(); flush(); expect([open.get(), rToggle.container.textContent]).toEqual([true, 'true']);

    const tag = signal<string>('h2'), rDyn = env.mount(() => <Dynamic component={tag.get()} class="t" id="x">hi</Dynamic>);
    tag.set('h3'); flush(); expect(rDyn.container.querySelector('h3#x.t')?.textContent).toBe('hi');

    const phase = signal<'idle' | 'busy' | 'error'>('idle'), runs: (string | null)[] = [];
    const MemoChild = (props: { src: string | null }) => (effect(() => void runs.push(props.src)), null);
    env.mount(() => <MemoChild src={phase.get() === 'error' ? null : 'a.png'} />);
    flush(); phase.set('busy'); flush(); phase.set('error'); flush(); expect(runs).toEqual(['a.png', null]);

    const cleanup = vi.fn(), s: Signal<number> = signal(0), Disp = () => (onCleanup(cleanup), <i>{s.get()}</i>);
    env.mount(() => <Disp />).unmount();
    expect(cleanup).toHaveBeenCalledOnce(); expect((s as unknown as { _targets: unknown })._targets).toBeUndefined();
  });

  it('delegates cleanly across detached/nested/re-entrant/throwing/co-mounted roots and cleans up on render() throw', () => {
    const timeoutSpy = env.spyOn(globalThis, 'setTimeout'), microtaskSpy = env.spyOn(globalThis, 'queueMicrotask');
    let calls = 0;
    const btn = env.mount(() => <button onclick={() => calls++}>go</button>).container.querySelector('button')!;
    const ev = new MouseEvent('click', { bubbles: true });
    btn.dispatchEvent(ev); btn.dispatchEvent(ev);
    expect([calls, timeoutSpy.mock.calls.length, microtaskSpy.mock.calls.length]).toEqual([2, 0, 0]);

    const detached = document.createElement('div');
    let dCalls = 0;
    env.mount(() => <button onclick={() => dCalls++}>d</button>, detached);
    detached.querySelector('button')!.click(); expect(dCalls).toBe(1);

    const errSeen: string[] = [];
    const rErr = env.mount(() => (
      <div onclick={(e) => errSeen.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button id="throws" onclick={(e) => { errSeen.push(`btn:${(e.currentTarget as Element).tagName}`); throw new Error('boom'); }}>err</button>
      </div>
    ));
    const errEv = new MouseEvent('click', { bubbles: true });
    expect(() => rErr.container.querySelector('#throws')!.dispatchEvent(errEv)).toThrow('boom');
    expect([errSeen, Object.getOwnPropertyDescriptor(errEv, 'currentTarget')]).toEqual([['btn:BUTTON', 'div:DIV'], undefined]);

    const log: string[] = [];
    let otherBtn!: HTMLButtonElement;
    const rRe = env.mount(() => (
      <div onclick={(e) => log.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button id="first" onclick={() => { log.push('first-before'); otherBtn.click(); log.push('first-after'); }}>1</button>
        <button id="second" ref={(el) => (otherBtn = el as HTMLButtonElement)} onclick={(e) => { log.push('second'); e.stopPropagation(); }}>2</button>
      </div>
    ));
    rRe.container.querySelector<HTMLButtonElement>('#first')!.click();
    expect(log).toEqual(['first-before', 'second', 'first-after', 'div:DIV']);

    const nestedLog: string[] = [];
    let innerMount!: HTMLDivElement;
    env.mount(() => <div id="outer" onclick={() => nestedLog.push('outer')}><div ref={(el) => (innerMount = el as HTMLDivElement)} /></div>);
    env.mount(() => (
      <div>
        <button id="bubble" onclick={() => nestedLog.push('inner')}>b</button>
        <button id="stop" onclick={(e) => { nestedLog.push('stop'); e.stopPropagation(); }}>s</button>
      </div>
    ), innerMount);
    innerMount.querySelector<HTMLButtonElement>('#bubble')!.click();
    innerMount.querySelector<HTMLButtonElement>('#stop')!.click();
    expect(nestedLog).toEqual(['inner', 'outer', 'stop']);

    const shared = env.bodyDiv();
    let clicksA = 0, dblA = 0;
    env.mount(() => <button id="a" onclick={() => clicksA++}>A</button>, shared);
    const mb = env.mount(() => <button id="b" onclick={() => {}}>B</button>, shared);
    mb.unmount(); mb.unmount();
    const btnA = shared.querySelector<HTMLButtonElement>('#a')!;
    btnA.click(); setDelegated(btnA, 'dblclick', () => dblA++); delegateEvents(['dblclick']);
    btnA.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect([clicksA, dblA]).toEqual([1, 1]);

    const undo = delegateRoot(env.bodyDiv());
    undo(); undo();

    const host = document.createElement('div');
    expect(() => rawRender(() => { throw new Error('render-boom'); }, host)).toThrow('render-boom');
    expect(host.childNodes).toHaveLength(0);
  });
});
