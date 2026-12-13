// @vitest-environment happy-dom
// DOM, templates, attributes, classes, styles, spreads, events, SVG, control flow (Show/Switch/Key/For/Index/Portal), and outros.
import { describe, expect, it, vi } from 'vitest';
import { createRoot, deep, Dynamic, effect, flush, For, Index, Key, Match, mergeProps, onCleanup, onMount, Portal, Show, signal, splitProps, Switch, type Signal } from 'fw';
import { bindStyle, className, setAttribute, spread, transition } from 'fw/internal';
import { setStyle, toClass } from './attrs';
import { insert, render as rawRender, run, setLeave } from './dom';
import { delegateEvents, delegateRoot, setDelegated } from './events';
import { expectSameNodes, html, useRuntimeTest } from '../testing';

const env = useRuntimeTest();
const text = (el: Element) => el.textContent;

describe('templates, text runs, insert, attributes, classes, styles & spreads', () => {
  it('renders templates/text runs/fragments/arrays, handles detached markers/tails, and splits non-text runs', () => {
    const n = signal(1), r1 = env.mount(() => <p class="a">Count: {n.get()} items</p>), textNode = r1.container.querySelector('p')!.childNodes[1];
    expect(html(r1.container)).toBe('<p class="a">Count: 1 items</p>');
    n.set(2); flush(); expect([text(r1.container), r1.container.querySelector('p')!.childNodes[1]]).toEqual(['Count: 2 items', textNode]);
    expect(env.mount(() => <div><b>a</b> <i>b</i>{'\n'}<u>c</u>{' '}text   spaced</div>).container.firstElementChild!.innerHTML).toBe('<b>a</b> <i>b</i>\n<u>c</u> text   spaced');
    const r3 = env.mount(() => <p title="a &amp; b">x&nbsp;y &lt; z</p>);
    expect([r3.container.querySelector('p')!.title, text(r3.container)]).toEqual(['a & b', 'x\u00a0y < z']);
    const m = signal(1), Pair = (p: { n: number }) => <><i>{p.n}</i>{p.n + 1}</>;
    const r4 = env.mount(() => <div><Pair n={m.get()} /></div>), iEl = r4.container.querySelector('i');
    m.set(5); flush(); expect([html(r4.container.firstElementChild!), r4.container.querySelector('i')]).toEqual(['<i>5</i>6', iEl]);
    const v = signal<unknown>('x'), div = env.mount(() => <div><span>a</span>{v.get() as JSX.Element}<span>b</span></div>).container.firstElementChild!;
    for (const [val, want] of [[null, '<span>a</span><span>b</span>'], [['p', 'q'], '<span>a</span>pq<span>b</span>'], [document.createElement('hr'), '<span>a</span><hr><span>b</span>'], [false, '<span>a</span><span>b</span>'], [7, '<span>a</span>7<span>b</span>']] as [unknown, string][]) { v.set(val); flush(); expect(html(div)).toBe(want); }

    const parent = document.createElement('div'), lead = document.createElement('i'), marker = document.createComment('end');
    parent.append(lead, marker);
    const n1 = Object.assign(document.createElement('span'), { textContent: 'x' }), n2 = Object.assign(document.createElement('b'), { textContent: 'y' });
    insert(parent, n1, marker, null); expectSameNodes([...parent.childNodes], [lead, n1, marker]);
    insert(parent, n2, marker, n1); expectSameNodes([...parent.childNodes], [lead, n2, marker]);
    const host = document.createElement('div'), mk = host.appendChild(document.createComment('end')), val = signal<Node | string | null>(document.createElement('span'));
    env.root(() => insert(host, () => val.get(), mk)); flush();
    host.querySelector('span')!.remove(); document.createElement('div').appendChild(mk);
    val.set('replacement'); flush(); expect(text(host)).toBe('replacement');
    mk.remove(); val.set(null); expect(() => flush()).not.toThrow();

    const frag = (s: string) => { const f = document.createDocumentFragment(); f.appendChild(document.createTextNode(s)); return f; };
    const items = signal<unknown[]>([frag('old')]), el = env.mount(() => <div>{items.get() as JSX.Element}</div>).container.firstElementChild!;
    expect(text(el)).toBe('old'); items.set([frag('new')]); flush(); expect(text(el)).toBe('new');
    let reads = 0; const oneShot: unknown[] = [];
    Object.defineProperty(oneShot, 0, { enumerable: true, get: () => (++reads === 1 ? document.createTextNode('once') : 'twice') });
    oneShot.length = 1; items.set(oneShot); flush(); expect([reads, text(el)]).toEqual([1, 'once']);

    const list = signal(['a', 'b']), d = env.mount(() => <div><For each={list.get()} key={(x) => x}>{(item) => <span>{item()}</span>}</For><p class="after">tail</p></div>).container.querySelector('div')!;
    flush(); d.querySelectorAll('span')[1]!.remove(); list.set(['a', 'b', 'c']); flush(); expect([...d.children].map((c) => c.textContent)).toEqual(['a', 'c', 'tail']);
    d.querySelectorAll('span')[0]!.remove(); list.set(['c', 'b', 'a']); expect(() => flush()).not.toThrow(); expect(d.lastElementChild?.className).toBe('after');

    const a = signal(1), b = signal(60), p = env.mount(() => <p>Epoch {a.get()}/{b.get()}</p>).container.querySelector('p')!, first = p.firstChild;
    expect([p.childNodes.length, text(p)]).toEqual([1, 'Epoch 1/60']);
    a.set(2); flush(); expect([text(p), p.childNodes.length, p.firstChild]).toEqual(['Epoch 2/60', 1, first]);
    let made = 0; const label = signal('L'), withIcon = signal(false), Icon = () => (made++, <svg />);
    const btn = env.mount(() => <button>{withIcon.get() ? <Icon /> : null}{label.get()}</button>).container.querySelector('button')!;
    withIcon.set(true); flush(); expect(btn.querySelector('svg')).not.toBeNull();
    label.set('M'); flush(); expect([text(btn), made, btn.firstChild]).toEqual(['M', 1, btn.querySelector('svg')]);
    const active = signal(true), badge = () => Object.assign(document.createElement('strong'), { textContent: 'live' });
    const rr = env.mount(() => { const h = document.createElement('p'); run(h.appendChild(document.createTextNode('')), [() => (active.get() ? 'on' : 'off'), ': ', () => (active.get() ? badge() : 'idle')]); return h; });
    flush(); expect([text(rr.container), rr.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
    active.set(false); flush(); expect([text(rr.container), rr.container.querySelector('strong')]).toEqual(['off: idle', null]);
    active.set(true); flush(); expect([text(rr.container), rr.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
  });

  it('handles attributes, properties, class/style/spreads, camelCase events, xlink, and typed select options', () => {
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
    v.set(undefined); flush();
    expect([b.hasAttribute('aria-expanded'), sc.getAttribute('spellcheck'), sc.getAttribute('aria-hidden'), sc.hasAttribute('disabled'), ind.indeterminate, ind.checked, ind.defaultValue, ind.hasAttribute('defaultvalue'), container.querySelector('video')!.muted]).toEqual([false, 'false', 'true', false, true, true, 'dv', false, true]);

    const on = signal(false), k = signal<string | string[]>('a b');
    const rCls = env.mount(() => <div><span class="s" class:on={on.get()} /><i class={k.get()} class:on={on.get()} /></div>);
    on.set(true); flush(); k.set(['c', 'd']); flush();
    expect([rCls.container.querySelector('span')!.className, rCls.container.querySelector('i')!.className]).toEqual(['s on', 'c d on']);
    const dirs = signal<Record<string, unknown> | undefined>({ active: false, extra: true }), el = document.createElement('div');
    env.root(() => className(el, () => 'base active', 'fw-s', () => dirs.get() as Record<string, unknown>));
    expect([el.classList.contains('base'), el.classList.contains('active'), el.classList.contains('extra')]).toEqual([true, false, true]);
    dirs.set({}); flush(); expect([el.classList.contains('active'), el.classList.contains('extra'), el.classList.contains('fw-s')]).toEqual([true, false, true]);
    dirs.set(undefined); flush(); expect([el.classList.contains('active'), toClass('alpha beta', undefined, { '': false, alpha: false }), toClass('alpha', 'fw-s', { '': true })]).toEqual([true, 'beta', 'alpha fw-s']);

    const top = signal<string | number | undefined | null>(3), c = signal('red'), width = signal<string | undefined>('12px'), objActive = signal(true), padVal = signal<string | undefined>('12px');
    const rSt = env.mount(() => (
      <div>
        <p style="color: blue" style:top={top.get() === undefined ? undefined : `${top.get()}px`} />
        <i style={{ color: c.get(), '--x': '2px', top: '9px' }} style:top={top.get() === 3 ? '2px' : '5px'} />
        <span class="s1" style:top={top.get() === 3 ? undefined : top.get()} style:width={width.get()} />
        <span class="s2" style:color="red" style:opacity={0} style:margin="" />
        <div class="box" style={objActive.get() ? { color: 'red', paddingLeft: padVal.get() } : ''} />
      </div>
    ));
    const p = rSt.container.querySelector('p')!, i = rSt.container.querySelector('i')!, s1 = rSt.container.querySelector<HTMLElement>('.s1')!, s2 = rSt.container.querySelector<HTMLElement>('.s2')!, box = rSt.container.querySelector<HTMLElement>('.box')!;
    expect([p.style.color, p.style.top, i.style.getPropertyValue('--x'), i.style.top, s2.style.opacity, s2.style.margin]).toEqual(['blue', '3px', '2px', '2px', '0', '']);
    top.set(0); c.set('blue'); width.set(''); padVal.set(''); flush();
    expect([i.style.color, i.style.top, s1.style.top, s1.style.width, box.style.paddingLeft]).toEqual(['blue', '5px', '0px', '', '']);
    top.set(undefined); objActive.set(false); flush(); expect([p.style.top, s1.style.top, box.style.color]).toEqual(['', '', '']);
    const existing = document.createElement('div'); existing.setAttribute('style', 'color: red'); setStyle(existing, undefined, undefined, undefined); expect(existing.hasAttribute('style')).toBe(false);

    const active = signal(true), imp = signal<Record<string, string | null>>({ color: 'blue', 'margin-left': '2px' }), normal = signal<Record<string, string>>({ margin: '10px' }), impEl = document.createElement('div');
    env.root(() => bindStyle(impEl, () => (active.get() ? { color: 'red', paddingLeft: '6px' } : ''), () => normal.get(), () => imp.get()));
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.getPropertyValue('margin-left')]).toEqual(['blue', 'important', '2px']);
    active.set(false); flush(); expect([impEl.style.paddingLeft, impEl.style.getPropertyValue('color')]).toEqual(['', 'blue']);
    active.set(true); normal.set({ margin: '20px' }); imp.set({ color: null, 'margin-left': null }); flush();
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.getPropertyValue('margin-top'), impEl.style.getPropertyValue('margin-left')]).toEqual(['red', '', '20px', '20px']);
    const obj = signal<Record<string, string | null>>({ margin: '10px', marginLeft: '2px' }), elA = env.mount(() => <div style={obj.get()} />).container.firstElementChild as HTMLDivElement;
    obj.set({ margin: '20px', marginLeft: null }); flush(); expect([elA.style.marginTop, elA.style.marginLeft]).toEqual(['20px', '']);

    // Spreads, listeners, xlink, write avoidance, booleans, and select options.
    const extra = signal<Record<string, unknown>>({ title: 'a', 'data-x': 1 }), click = vi.fn();
    const btn = env.mount(() => <button class="base" {...extra.get()} onclick={click} />).container.querySelector('button')!;
    expect([btn.title, btn.getAttribute('data-x'), btn.className]).toEqual(['a', '1', 'base']);
    extra.set({ class: 'other', 'aria-label': 'L' }); flush(); btn.click();
    expect([btn.hasAttribute('title'), btn.getAttribute('aria-label'), click.mock.calls.length]).toEqual([false, 'L', 1]);

    const h1 = vi.fn(), h2 = vi.fn(), fp = signal<Record<string, unknown>>({ onfocus: h1, title: 'one' });
    const input = env.mount(() => <input {...fp.get()} />).container.querySelector('input')!;
    input.dispatchEvent(new FocusEvent('focus')); fp.set({ onfocus: h2, title: 'two' }); flush();
    input.dispatchEvent(new FocusEvent('focus')); fp.set({ title: 'three' }); flush(); input.dispatchEvent(new FocusEvent('focus'));
    expect([h1.mock.calls.length, h2.mock.calls.length, input.title]).toEqual([1, 1, 'three']);

    const clicks: string[] = [], custom: string[] = [], evProps = signal<Record<string, unknown>>({ onclick: () => clicks.push('lower'), onValueChanged: () => custom.push('changed') });
    const rEv = env.mount(() => <button {...evProps.get()}>go</button>), evBtn = rEv.container.querySelector('button')!;
    evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); evBtn.dispatchEvent(new CustomEvent('ValueChanged'));
    evProps.set({ onClick: () => clicks.push('camel') }); flush(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect([clicks, custom]).toEqual([['lower', 'camel'], ['changed']]);
    rEv.unmount(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicks).toHaveLength(2);

    const XLINK_NS = 'http://www.w3.org/1999/xlink', xp = signal<Record<string, unknown>>({ 'xlink:href': '#icon-b' }), useEl = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    env.root(() => spread(useEl, () => xp.get())); expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-b');
    xp.set({}); flush(); expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);
    setAttribute(useEl, 'xlink:href', '#icon-a'); expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-a');
    setAttribute(useEl, 'xlink:href', null); expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);

    const tSig = signal('a'), onSig = signal(true), sEl = document.createElement('div'), writes = env.spyPropWrites(sEl, 'className', Element.prototype);
    env.root(() => spread(sEl, () => ({ class: 'base', title: tSig.get() }), 'fw-test', () => ({ on: onSig.get() })));
    flush(); const initWrites = writes.length; tSig.set('b'); onSig.set(false); flush();
    expect([sEl.getAttribute('title'), sEl.classList.contains('on'), writes.length]).toEqual(['b', false, initWrites]);

    const chkIn = Object.assign(document.createElement('input'), { type: 'checkbox' }), pSig = signal<Record<string, unknown>>({ class: 'base active', indeterminate: true, disabled: true }), dSig = signal<Record<string, unknown> | undefined>({ active: true, extra: true });
    env.root(() => spread(chkIn, () => pSig.get(), 'fw-s', () => dSig.get()));
    flush(); dSig.set({}); pSig.set({ class: 'base active' }); flush();
    expect([chkIn.indeterminate, chkIn.disabled, chkIn.classList.contains('extra'), chkIn.classList.contains('active'), chkIn.classList.contains('fw-s')]).toEqual([false, false, false, true, true]);

    const one = signal<number>(1), many = signal<number[]>([1]), optExtra = { title: 'opt' };
    const [bound, multi] = env.mount(() => <div><select bind:value={one}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select><select multiple bind:value={many}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select></div>).container.querySelectorAll('select');
    flush(); expect([bound!.selectedIndex, [...multi!.options].map((o) => o.selected)]).toEqual([1, [false, true]]);
    bound!.selectedIndex = 0; bound!.dispatchEvent(new Event('change')); expect(one.get()).toBe(0);
  });
});

describe('events, SVG, components & multi-root delegation', () => {
  it('handles delegated/direct/capture events, SVG, Dynamic, memoized props, multi-root delegation, and render() throw', () => {
    const log: string[] = [], scroll = vi.fn(), capture = vi.fn(), late = vi.fn(), h = signal<() => void>(() => {});
    const Btn = (p: { onclick: () => void }) => <button class="late" onclick={p.onclick} />;
    const { container, unmount } = env.mount(() => (
      <div onscroll={scroll} onclickcapture={capture} onclick={(e) => log.push(`div ${(e.currentTarget as Element).tagName}`)}>
        <button class="inner" onclick={(e) => log.push(`button ${(e.currentTarget as Element).tagName}`)}><span>x</span></button>
        <a onclick={(e) => { log.push('a'); e.stopPropagation(); }}>y</a><Btn onclick={h.get()} />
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
    const rToggle = env.mount(() => <Toggle bind:open={open} />); rToggle.container.querySelector('button')!.click(); flush(); expect([open.get(), text(rToggle.container)]).toEqual([true, 'true']);
    const tag = signal<string>('h2'), rDyn = env.mount(() => <Dynamic component={tag.get()} class="t" id="x">hi</Dynamic>);
    tag.set('h3'); flush(); expect(rDyn.container.querySelector('h3#x.t')?.textContent).toBe('hi');
    const phase = signal<'idle' | 'busy' | 'error'>('idle'), runs: (string | null)[] = [], MemoChild = (props: { src: string | null }) => (effect(() => void runs.push(props.src)), null);
    env.mount(() => <MemoChild src={phase.get() === 'error' ? null : 'a.png'} />); flush(); phase.set('busy'); flush(); phase.set('error'); flush(); expect(runs).toEqual(['a.png', null]);
    const cleanup = vi.fn(), s: Signal<number> = signal(0), Disp = () => (onCleanup(cleanup), <i>{s.get()}</i>);
    env.mount(() => <Disp />).unmount(); expect([cleanup.mock.calls.length, (s as unknown as { _targets: unknown })._targets]).toEqual([1, undefined]);

    // Detached/nested/re-entrant/throwing/co-mounted roots.
    const timeoutSpy = env.spyOn(globalThis, 'setTimeout'), microtaskSpy = env.spyOn(globalThis, 'queueMicrotask');
    let calls = 0; const btn1 = env.mount(() => <button onclick={() => calls++}>go</button>).container.querySelector('button')!, ev = new MouseEvent('click', { bubbles: true });
    btn1.dispatchEvent(ev); btn1.dispatchEvent(ev); expect([calls, timeoutSpy.mock.calls.length, microtaskSpy.mock.calls.length]).toEqual([2, 0, 0]);
    const detached = document.createElement('div'); let dCalls = 0; env.mount(() => <button onclick={() => dCalls++}>d</button>, detached); detached.querySelector('button')!.click(); expect(dCalls).toBe(1);
    const errSeen: string[] = [], rErr = env.mount(() => <div onclick={(e) => errSeen.push(`div:${(e.currentTarget as Element).tagName}`)}><button id="throws" onclick={(e) => { errSeen.push(`btn:${(e.currentTarget as Element).tagName}`); throw new Error('boom'); }}>err</button></div>);
    const errEv = new MouseEvent('click', { bubbles: true }); expect(() => rErr.container.querySelector('#throws')!.dispatchEvent(errEv)).toThrow('boom');
    expect([errSeen, Object.getOwnPropertyDescriptor(errEv, 'currentTarget')]).toEqual([['btn:BUTTON', 'div:DIV'], undefined]);
    const reLog: string[] = []; let otherBtn!: HTMLButtonElement;
    const rRe = env.mount(() => <div onclick={(e) => reLog.push(`div:${(e.currentTarget as Element).tagName}`)}><button id="first" onclick={() => { reLog.push('first-before'); otherBtn.click(); reLog.push('first-after'); }}>1</button><button id="second" ref={(el) => (otherBtn = el as HTMLButtonElement)} onclick={(e) => { reLog.push('second'); e.stopPropagation(); }}>2</button></div>);
    rRe.container.querySelector<HTMLButtonElement>('#first')!.click(); expect(reLog).toEqual(['first-before', 'second', 'first-after', 'div:DIV']);
    const nestedLog: string[] = []; let innerMount!: HTMLDivElement;
    env.mount(() => <div id="outer" onclick={() => nestedLog.push('outer')}><div ref={(el) => (innerMount = el as HTMLDivElement)} /></div>);
    env.mount(() => <div><button id="bubble" onclick={() => nestedLog.push('inner')}>b</button><button id="stop" onclick={(e) => { nestedLog.push('stop'); e.stopPropagation(); }}>s</button></div>, innerMount);
    innerMount.querySelector<HTMLButtonElement>('#bubble')!.click(); innerMount.querySelector<HTMLButtonElement>('#stop')!.click(); expect(nestedLog).toEqual(['inner', 'outer', 'stop']);
    const shared = env.bodyDiv(); let clicksA = 0, dblA = 0;
    env.mount(() => <button id="a" onclick={() => clicksA++}>A</button>, shared); const mb = env.mount(() => <button id="b" onclick={() => {}}>B</button>, shared);
    mb.unmount(); mb.unmount(); const btnA = shared.querySelector<HTMLButtonElement>('#a')!;
    btnA.click(); setDelegated(btnA, 'dblclick', () => dblA++); delegateEvents(['dblclick']); btnA.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect([clicksA, dblA]).toEqual([1, 1]);
    const undo = delegateRoot(env.bodyDiv()); undo(); undo();
    const host = document.createElement('div'); expect(() => rawRender(() => { throw new Error('render-boom'); }, host)).toThrow('render-boom'); expect(host.childNodes).toHaveLength(0);
  });
});

describe('control flow: Show, Switch, Key, Dynamic, For, Index, Portal & outros', () => {
  it('handles Show, Switch/Match, Key, JSX conditionals, Dynamic refs, reactive fallbacks, and branch transition throws', () => {
    const v = signal<number | null>(1), created = vi.fn(), disposed = vi.fn(), Inner = (p: { v: () => number }) => (created(), onCleanup(disposed), <b>{p.v()}</b>);
    const r1 = env.mount(() => <div><Show when={v.get()} fallback={<i>none</i>}>{(n) => <Inner v={n} />}</Show></div>), b = r1.container.querySelector('b');
    v.set(2); flush(); expect([text(r1.container), created.mock.calls.length, r1.container.querySelector('b')]).toEqual(['2', 1, b]);
    v.set(null); flush(); expect([text(r1.container), disposed.mock.calls.length]).toEqual(['none', 1]);
    const kv = signal('a'), r2 = env.mount(() => <Show when={kv.get()} keyed>{(x) => <b>{x()}</b>}</Show>), kb = r2.container.querySelector('b');
    kv.set('b'); flush(); expect([text(r2.container), r2.container.querySelector('b') !== kb]).toEqual(['b', true]);
    const n = signal(1), made = vi.fn(), Big = () => (made(), <b>big</b>), r4 = env.mount(() => <div>{n.get() > 5 ? <Big /> : n.get() > 2 ? 'mid' : <i>{n.get()}</i>}</div>);
    n.set(3); flush(); expect(text(r4.container)).toBe('mid'); n.set(6); flush(); n.set(7); flush(); expect(made).toHaveBeenCalledTimes(1);

    const outer = signal(true), count = signal(1), staticZero = 0; let childMounts = 0; const Child = () => (childMounts++, <span class="child">ok</span>);
    const r5 = env.mount(() => <div><section class="t">{outer.get() && (count.get() ? <Child /> : <em class="alt">no</em>)}</section><section class="z">{staticZero && <u>nope</u>}</section></div>);
    flush(); const firstChild = r5.container.querySelector('.child'); count.set(2); flush();
    expect([r5.container.querySelector('.child'), childMounts, r5.container.querySelector('.z')?.textContent]).toEqual([firstChild, 1, '']);
    count.set(0); flush(); expect(r5.container.querySelector('.t')?.textContent).toBe('no');

    const sw = signal(1), rSw = env.mount(() => <Switch fallback={<i>other</i>}><Match when={sw.get() === 1}>one</Match><Match when={sw.get() === 2}>two</Match></Switch>);
    expect(text(rSw.container)).toBe('one'); sw.set(2); flush(); expect(text(rSw.container)).toBe('two'); sw.set(3); flush(); expect(text(rSw.container)).toBe('other');
    const k = signal('a'), other = signal(0), kMade = vi.fn(), KC = () => (kMade(), <b>{other.get()}</b>);
    env.mount(() => <Key when={k.get()}>{() => <KC />}</Key>); other.set(1); flush(); expect(kMade).toHaveBeenCalledTimes(1); k.set('b'); flush(); expect(kMade).toHaveBeenCalledTimes(2);
    const tag = signal<'button' | 'a'>('button'), elRef = signal<Element | undefined>(undefined), rDyn = env.mount(() => <Dynamic component={tag.get()} ref={elRef}>go</Dynamic>);
    flush(); expect(elRef.peek()?.tagName).toBe('BUTTON'); tag.set('a'); flush(); expect(elRef.peek()?.tagName).toBe('A'); rDyn.unmount(); expect(elRef.peek()).toBeUndefined();
    let refReads = 0, gotRef: Element | undefined;
    const oneShotRefProps = { component: 'span', get ref() { return ++refReads === 1 ? (el: Element) => { gotRef = el; } : undefined; } };
    const rDynGet = env.mount(() => Dynamic(oneShotRefProps));
    flush(); expect([refReads, gotRef?.tagName]).toEqual([1, 'SPAN']); rDynGet.unmount();

    const ok = signal(false), msg = signal('loading'), items = signal<string[]>([]), emptyText = signal('empty');
    const rFb = env.mount(() => <div><section class="s"><Show when={ok.get()} fallback={msg.get()}>{() => <span>main</span>}</Show></section><section class="f"><For each={items.get()} key={(x) => x} fallback={emptyText.get()}>{(x) => <span>{x()}</span>}</For></section><section class="i"><Index each={items.get()} fallback={emptyText.get()}>{(x) => <span>{x()}</span>}</Index></section></div>);
    flush(); msg.set('still'); emptyText.set('zero'); flush(); expect(['.s', '.f', '.i'].map((s) => rFb.container.querySelector(s)?.textContent)).toEqual(['still', 'zero', 'zero']);
    ok.set(true); items.set(['one']); flush(); expect(['.s', '.f', '.i'].map((s) => rFb.container.querySelector(s)?.textContent)).toEqual(['main', 'one', 'one']);

    const tMode = signal<'a' | 'throw' | 'b'>('a'); let leaveCalls = 0; const outFn = () => (leaveCalls++, { duration: 0 });
    const rTr = env.mount(() => <div><Show when={tMode.get()} keyed>{(val) => { if (val() === 'throw') throw new Error('branch-boom'); if (val() === 'b') return <em>b</em>; const el = <b>a</b> as unknown as HTMLElement; transition(el, outFn, undefined, 2); return el; }}</Show></div>);
    flush(); tMode.set('throw'); expect(() => flush()).toThrow('branch-boom'); tMode.set('b'); flush(); expect([leaveCalls, text(rTr.container)]).toEqual([1, 'b']);
  });

  it('reconciles For (fast paths, random reorders, focus, duplicates, SameValueZero, throws), Index, deep(), outros, and Portal', () => {
    const mk = (id: number, label = `L${id}`) => ({ id, label });
    const setup = (initial: { id: number; label: string }[]) => { const list = signal(initial), r = env.mount(() => <ul><For each={list.get()} key={(x) => x.id} fallback={<li>empty</li>}>{(item, i) => <li>{i()}:{item().label}</li>}</For></ul>); return { list, ...r, ul: r.container.querySelector('ul')!, lis: () => [...r.container.querySelectorAll('li')] }; };
    const items = [1, 2, 3, 4, 5].map((id) => mk(id)), s0 = setup(items), before = s0.lis();
    s0.list.set([items[4]!, items[1]!, items[2]!, items[3]!, items[0]!]); flush(); expectSameNodes(s0.lis(), [before[4]!, before[1]!, before[2]!, before[3]!, before[0]!]);
    s0.list.set([{ id: 5, label: 'five' }, ...s0.list.peek().slice(1)]); flush(); expect([s0.lis()[0], s0.lis()[0]!.textContent]).toEqual([before[4], '0:five']);
    s0.list.set([]); flush(); expect(text(s0.container)).toBe('empty'); s0.list.set(items.slice(0, 2)); flush(); expect(text(s0.container)).toBe('0:L11:L2');

    const items20 = Array.from({ length: 20 }, (_, i) => mk(i, String(i))), s20 = setup(items20), spy = env.spyOn(s20.ul, 'insertBefore'), next = items20.slice();
    [next[1], next[18]] = [next[18]!, next[1]!]; s20.list.set(next); flush(); expect(spy).toHaveBeenCalledTimes(2);
    const items30 = Array.from({ length: 30 }, (_, i) => mk(i, String(i))), s30 = setup(items30); let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    for (let round = 0; round < 15; round++) { const n = items30.filter(() => rand() > 0.3).sort(() => rand() - 0.5); s30.list.set(n); flush(); expect(s30.lis().map((li) => li.textContent)).toEqual(n.map((x, i) => `${i}:${x.label}`)); }

    const sf = setup([mk(1), mk(2), mk(3), mk(4), mk(5)]), fIns = env.spyOn(sf.ul, 'insertBefore'), fRep = env.spyOn(sf.ul, 'replaceChild');
    const bSwap = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush(); expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bSwap[0]!, bSwap[2]!, bSwap[1]!, bSwap[3]!, bSwap[4]!]);
    fIns.mockClear(); const bRotR = sf.lis(); sf.list.set([mk(1), mk(4), mk(3), mk(2), mk(5)]); flush(); expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotR[0]!, bRotR[3]!, bRotR[1]!, bRotR[2]!, bRotR[4]!]);
    fIns.mockClear(); const bRotL = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush(); expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotL[0]!, bRotL[2]!, bRotL[3]!, bRotL[1]!, bRotL[4]!]);
    fRep.mockClear(); const bRep = sf.lis(); sf.list.set([mk(1), mk(3), mk(99), mk(4), mk(5)]); flush(); expect([fRep.mock.calls.length, sf.lis()[0] === bRep[0], sf.lis()[2] !== bRep[2], sf.lis()[2]!.textContent]).toEqual([1, true, true, '2:L99']);

    const fl = signal([1, 2, 3, 4, 5]), rf = env.mount(() => <section><button id="outside">out</button><ul><For each={fl.get()}>{(n) => <li><input value={String(n())} /></li>}</For></ul></section>);
    const outside = rf.container.querySelector<HTMLButtonElement>('#outside')!, ul = rf.container.querySelector('ul')!;
    const rowSpies = [...ul.querySelectorAll('li')].map((li) => env.spyOn(li, 'contains')), parentSpy = env.spyOn(ul, 'contains');
    outside.focus(); fl.set([5, 3, 1, 4, 2]); flush(); expect([parentSpy.mock.calls.length, document.activeElement]).toEqual([1, outside]);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();
    const target = ul.querySelectorAll('input')[0]!; target.focus(); fl.set([4, 2, 5, 1, 3]); flush(); expect(document.activeElement).toBe(target);
    const doomed = ul.querySelectorAll('input')[0]!; doomed.focus(); fl.set([3, 1, 5, 2]); flush(); expect(document.activeElement).not.toBe(doomed);

    const dup = signal(['a', 'x', 'a', 'b', 'y', 'a']), rd = env.mount(() => <p><For each={dup.get()}>{(x) => <i>{x()}</i>}</For></p>), b1 = [...rd.container.querySelectorAll('i')];
    dup.set(['a', 'b', 'a', 'x', 'a', 'y']); flush(); expectSameNodes([...rd.container.querySelectorAll('i')], [b1[0]!, b1[3]!, b1[2]!, b1[1]!, b1[5]!, b1[4]!]);
    const svz = signal([{ k: Number.NaN, label: 'n0' }, { k: -0, label: 'z0' }, { k: 1, label: 'o0' }]); let created = 0;
    const rSvz = env.mount(() => <ul><For each={svz.get()} key={(x) => x.k}>{(item) => (created++, <li>{item().label}</li>)}</For></ul>);
    flush(); const [liNan, liZero, liOne] = [...rSvz.container.querySelectorAll('li')];
    svz.set([{ k: 1, label: 'o1' }, { k: +0, label: 'z1' }, { k: Number.NaN, label: 'n1' }]); flush();
    expectSameNodes([...rSvz.container.querySelectorAll('li')], [liOne!, liZero!, liNan!]); expect([created, text(rSvz.container)]).toEqual([3, 'o1z1n1']);

    const f1 = vi.fn(() => 'one'), f2 = vi.fn(() => 'two'), fnList = signal<Array<() => string>>([f1]), rFn = env.mount(() => <p><For each={fnList.get()} key={(_, i) => i}>{(fn) => <i>{fn()()}</i>}</For></p>);
    fnList.set([f2]); flush(); expect([text(rFn.container), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['two', 1, 1]);
    const rows = signal([1, 2]), showInner = signal(true), outSpy = vi.fn(), fastOut = () => (outSpy(), { duration: 0 });
    const rOut = env.mount(() => <ul><For each={rows.get()}>{(id) => <li><Show when={showInner.get()}><span out:fastOut={{}}>{id()}</span></Show></li>}</For></ul>);
    showInner.set(false); flush(); rows.set([1]); flush(); expect([outSpy.mock.calls.length, rOut.container.querySelectorAll('li').length]).toEqual([2, 1]);

    const mounted: string[] = [], disp: string[] = [], tList = signal(['a']);
    const va = env.mount(() => <div><For each={tList.get()} key={(x) => x}>{(item) => { const v = item(); onMount(() => void mounted.push(v)); onCleanup(() => void disp.push(v)); if (v === 'bad') throw new Error('row-boom'); return <span>{v}</span>; }}</For></div>);
    flush(); tList.set(['a', 'x', 'bad']); expect(() => flush()).toThrow('row-boom'); expect([disp, mounted]).toEqual([['bad', 'x'], ['a']]);
    tList.set(['a', 'ok']); flush(); expect([text(va.container), mounted]).toEqual(['aok', ['a', 'ok']]);
    const cleaned: string[] = []; let failClean = 'a'; const cItems = signal(['a', 'b', 'c']);
    const vc = env.mount(() => <div><For each={cItems.get()} key={(x) => x}>{(item) => { const v = item(); onCleanup(() => { cleaned.push(v); if (v === failClean) { failClean = ''; throw new Error(`boom:${v}`); } }); return <span>{v}</span>; }}</For></div>);
    flush(); cItems.set([]); expect(() => flush()).toThrow('boom:a'); expect([cleaned, text(vc.container)]).toEqual([['a', 'b', 'c'], '']);
    cItems.set(['x', 'y']); flush(); expect(text(vc.container)).toBe('xy');

    // Index, deep(), single-node outro, and Portal
    const l1 = signal(['a', 'b']), r1 = env.mount(() => <p><Index each={l1.get()} fallback={<em>empty</em>}>{(x, i) => <i>{i}{x()}</i>}</Index></p>), first = r1.container.querySelector('i');
    l1.set(['z', 'b', 'c']); flush(); expect([text(r1.container), r1.container.querySelector('i')]).toEqual(['0z1b2c', first]);
    l1.set([]); flush(); expect(text(r1.container)).toBe('empty');
    const l3 = signal<string[] | undefined>([]), reader = Index({ get each() { return l3.get(); }, fallback: 'empty', children: (item) => item }) as () => unknown[], seen = env.watch(() => reader()), emptyArr = reader();
    l3.set([]); flush(); l3.set(undefined); flush(); expect([reader(), seen.length]).toEqual([emptyArr, 1]);
    l3.set(['a', 'b']); flush(); const twoArr = reader(); l3.set(['x', 'y']); flush(); expect([reader(), seen.length]).toEqual([twoArr, 2]);
    const l4 = signal<string[]>([]), r4 = env.mount(() => <p><Index each={l4.get()} fallback={<em>empty</em>}>{(item, i) => { if (item() === 'boom') throw new Error(`row ${i}`); return <i>{item()}</i>; }}</Index></p>);
    l4.set(['ok', 'boom']); expect(() => flush()).toThrow('row 1'); l4.set(['ok']); flush(); expect(text(r4.container)).toBe('ok');

    const dList = deep(['a']), rd2 = env.mount(() => <div><ul><For each={dList}>{(x) => <li>{x()}</li>}</For></ul><ol><Index each={dList}>{(x) => <li>{x()}</li>}</Index></ol></div>);
    dList.push('b'); flush(); dList[0] = 'c'; flush(); dList.splice(0, 1); flush(); expect([text(rd2.container.querySelector('ul')!), text(rd2.container.querySelector('ol')!)]).toEqual(['b', 'b']);

    const mode = signal<'outro' | 'text1' | 'text2' | 'elem'>('outro'); let finishOutro: (() => void) | undefined;
    const leaveSpy = vi.fn((done: () => void) => { finishOutro = done; }), host = document.createElement('div');
    env.root(() => insert(host, () => { const m = mode.get(); if (m === 'outro') { const el = Object.assign(document.createElement('p'), { textContent: 'leaving' }); setLeave(el, leaveSpy); return el; } return m === 'elem' ? Object.assign(document.createElement('strong'), { textContent: 'el' }) : m; }));
    flush(); mode.set('text1'); flush(); mode.set('text2'); flush(); expect([leaveSpy.mock.calls.length, host.querySelector('p') !== null, text(host)]).toEqual([1, true, 'leavingtext2']);
    finishOutro!(); expect([host.querySelector('p'), text(host)]).toEqual([null, 'text2']);

    const m1 = env.bodyDiv('before '), t2 = env.bodyDiv(), pTarget = signal<Node>(m1), shown = signal(true), pLabel = signal('one');
    const rp = env.mount(() => <Show when={shown.get()}><Portal mount={pTarget.get()}><b>{pLabel.get()}</b></Portal></Show>);
    m1.append(' after'); expect(text(m1)).toBe('before one after'); pLabel.set('two'); flush(); expect(text(m1)).toBe('before two after');
    pTarget.set(t2); flush(); expect([text(m1), text(t2)]).toEqual(['before  after', 'two']);
    shown.set(false); flush(); expect(t2.childNodes).toHaveLength(0); rp.unmount();
    const mErr = env.bodyDiv('stay'), pCleaned = vi.fn(), Good = () => (onCleanup(pCleaned), <b>partial</b>), Bad = () => { throw new Error('portal boom'); };
    expect(() => env.mount(() => <Portal mount={mErr}><Good /><Bad /></Portal>)).toThrow('portal boom'); expect([pCleaned.mock.calls.length, text(mErr)]).toEqual([1, 'stay']);
    const mSelf = env.bodyDiv(); let disposeRoot!: () => void;
    createRoot((d) => { disposeRoot = d; Portal({ mount: mSelf, children: [document.createElement('i'), () => (disposeRoot(), document.createElement('span'))] as unknown as JSX.Element }); });
    expect(mSelf.childNodes).toHaveLength(0);
    const slow = () => ({ duration: 50, css: (t: number) => `opacity: ${t}` }), md = env.bodyDiv('before '), sd = signal(true);
    const rpd = env.mount(() => <Portal mount={md}><Show when={sd.get()}><b out:slow={{}}>leaving</b></Show><i>live</i></Portal>);
    md.append(' after'); sd.set(false); flush(); expect(md.querySelector('b')).not.toBeNull();
    md.childNodes[1]!.remove(); rpd.unmount(); expect([md.querySelector('b'), md.querySelector('i'), text(md)]).toEqual([null, null, 'before  after']);
  });
});
