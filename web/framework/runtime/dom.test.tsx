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

function captureClickListener(target: EventTarget, proto: EventTarget) {
  let captured: EventListener | undefined;
  const spy = vi.spyOn(target, 'addEventListener').mockImplementation(function (this: EventTarget, type, listener, opts) {
    if (type === 'click' && typeof listener === 'function') captured = listener;
    return proto.addEventListener.call(this, type, listener, opts);
  });
  return { get: () => captured, restore: () => spy.mockRestore() };
}
const syntheticClick = (target: EventTarget, path: () => EventTarget[]) =>
  ({ type: 'click', target, bubbles: true, cancelBubble: false, composedPath: path }) as unknown as Event;

describe('templates, text runs & insert', () => {
  it('renders static HTML, reactive text, JSX whitespace, entities, fragments, and dynamic arrays/markers', () => {
    const n = signal(1);
    const r1 = env.mount(() => <p class="a">Count: {n.get()} items</p>);
    expect(html(r1.container)).toBe('<p class="a">Count: 1 items</p>');
    const textNode = r1.container.querySelector('p')!.childNodes[1];
    n.set(2); flush();
    expect(r1.container.textContent).toBe('Count: 2 items');
    expect(r1.container.querySelector('p')!.childNodes[1]).toBe(textNode);

    const r2 = env.mount(() => (
      <div>
        <b>a</b> <i>b</i>
        <u>c</u>
        {' '}
        text   spaced
        over lines
      </div>
    ));
    expect(r2.container.firstElementChild!.innerHTML).toBe('<b>a</b> <i>b</i><u>c</u> text   spaced over lines');

    const r3 = env.mount(() => <p title="a &amp; b">x&nbsp;y &lt; z</p>);
    expect([r3.container.querySelector('p')!.title, r3.container.querySelector('p')!.textContent]).toEqual(['a & b', 'x\u00a0y < z']);

    const m = signal(1);
    const Pair = (p: { n: number }) => <><i>{p.n}</i>{p.n + 1}</>;
    const r4 = env.mount(() => <div><Pair n={m.get()} /></div>);
    expect(html(r4.container.firstElementChild!)).toBe('<i>1</i>2');
    const iEl = r4.container.querySelector('i');
    m.set(5); flush();
    expect(html(r4.container.firstElementChild!)).toBe('<i>5</i>6');
    expect(r4.container.querySelector('i')).toBe(iEl);

    const v = signal<unknown>('x');
    const r5 = env.mount(() => <div><span>a</span>{v.get() as JSX.Element}<span>b</span></div>);
    const div = r5.container.firstElementChild!;
    for (const [value, expected] of [
      [null, '<span>a</span><span>b</span>'],
      [['p', 'q'], '<span>a</span>pq<span>b</span>'],
      [document.createElement('hr'), '<span>a</span><hr><span>b</span>'],
      [false, '<span>a</span><span>b</span>'],
      [7, '<span>a</span>7<span>b</span>'],
    ] as [unknown, string][]) { v.set(value); flush(); expect(html(div)).toBe(expected); }

    const a = signal('a'), b = signal('b');
    const r6 = env.mount(() => <p>{a.get()}{b.get()}</p>);
    for (const step of [() => a.set('A'), () => b.set('B'), () => a.set(''), () => a.set('x')]) { step(); flush(); }
    expect(r6.container.textContent).toBe('xB');
  });

  it('respects markers, detached/moved markers, DocumentFragment arrays, single-read indices, and detached tails', () => {
    const parent = document.createElement('div'), lead = document.createElement('i'), marker = document.createComment('end');
    parent.append(lead, marker);
    const node = Object.assign(document.createElement('span'), { textContent: 'x' });
    insert(parent, node, marker, null);
    expectSameNodes([...parent.childNodes], [lead, node, marker]);
    const node2 = Object.assign(document.createElement('b'), { textContent: 'y' });
    insert(parent, node2, marker, node);
    expectSameNodes([...parent.childNodes], [lead, node2, marker]);

    const hostAppend = document.createElement('div'), first = Object.assign(document.createElement('span'), { textContent: 'appended' });
    env.root(() => insert(hostAppend, () => [first], document.createComment('detached')));
    expect(() => flush()).not.toThrow();
    expect(hostAppend.querySelector('span')?.textContent).toBe('appended');

    const hostA = document.createElement('div'), hostB = document.createElement('div'), m = hostA.appendChild(document.createComment('end'));
    const val = signal<Node | string | null>(document.createElement('span'));
    env.root(() => insert(hostA, () => val.get(), m));
    flush();
    const initialSpan = hostA.querySelector('span')!;
    expect(initialSpan).toBeTruthy();
    initialSpan.remove(); hostB.appendChild(m);
    expect(() => { val.set('replacement'); flush(); }).not.toThrow();
    expect(hostA.textContent).toBe('replacement');
    m.remove();
    expect(() => { val.set(null); flush(); }).not.toThrow();

    const frag = (s: string) => { const f = document.createDocumentFragment(); f.appendChild(document.createTextNode(s)); return f; };
    const items = signal<unknown[]>([frag('old')]);
    const r1 = env.mount(() => <div>{items.get() as JSX.Element}</div>);
    expect(r1.container.firstElementChild!.textContent).toBe('old');
    items.set([frag('new')]); flush(); expect(r1.container.firstElementChild!.textContent).toBe('new');

    let reads = 0;
    const oneShot: unknown[] = [];
    Object.defineProperty(oneShot, 0, { enumerable: true, get: () => (++reads === 1 ? document.createTextNode('once') : 'twice') });
    oneShot.length = 1;
    items.set(oneShot); flush();
    expect([reads, r1.container.firstElementChild!.textContent]).toEqual([1, 'once']);

    const list = signal(['a', 'b']);
    const r2 = env.mount(() => <div><For each={list.get()} key={(x) => x}>{(item) => <span>{item()}</span>}</For><p class="after">tail</p></div>);
    flush();
    const div = r2.container.querySelector('div')!;
    div.querySelectorAll('span')[1]!.remove();
    list.set(['a', 'b', 'c']); flush();
    expect([...div.children].map((c) => c.textContent)).toEqual(['a', 'c', 'tail']);
    div.querySelectorAll('span')[0]!.remove();
    list.set(['c', 'b', 'a']); expect(() => flush()).not.toThrow();
    expect(div.lastElementChild?.className).toBe('after');
  });

  it('checks focus at most once across combined swap and rotation reorders', () => {
    const list = signal([0, 1, 2, 3, 4, 5]);
    const r = env.mount(() => (
      <section>
        <button id="outside">outside</button>
        <ul><For each={list.get()}>{(n) => <li><input value={String(n())} /></li>}</For></ul>
      </section>
    ));
    const outside = r.container.querySelector<HTMLButtonElement>('#outside')!;
    const ul = r.container.querySelector('ul')!;
    const init = [...ul.querySelectorAll('li')];
    const parentSpy = env.spyOn(ul, 'contains');
    const rowSpies = init.map((li) => env.spyOn(li, 'contains'));

    outside.focus();
    list.set([5, 4, 1, 2, 3, 0]); flush();
    expectSameNodes([...ul.querySelectorAll('li')], [init[5]!, init[4]!, init[1]!, init[2]!, init[3]!, init[0]!]);
    expect(parentSpy).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(outside);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();

    list.set([0, 1, 2, 3, 4, 5]); flush();
    parentSpy.mockClear();
    for (const s of rowSpies) s.mockClear();
    outside.focus();
    list.set([5, 2, 3, 4, 1, 0]); flush();
    expectSameNodes([...ul.querySelectorAll('li')], [init[5]!, init[2]!, init[3]!, init[4]!, init[1]!, init[0]!]);
    expect(parentSpy).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(outside);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();

    list.set([0, 1, 2, 3, 4, 5]); flush();
    const innerInput = init[4]!.querySelector('input')!;
    innerInput.focus();
    list.set([5, 4, 1, 2, 3, 0]); flush();
    expect(document.activeElement).toBe(innerInput);
  });

  it('renders text runs as one node, splits on non-text parts, preserves shared deps, snippets, and fragment runs', () => {
    const a = signal(1), b = signal(60);
    const r1 = env.mount(() => <p>Epoch {a.get()}/{b.get()}</p>);
    const p = r1.container.querySelector('p')!;
    expect([p.childNodes.length, p.textContent]).toEqual([1, 'Epoch 1/60']);
    const first = p.firstChild;
    a.set(2); flush();
    expect([p.textContent, p.childNodes.length]).toEqual(['Epoch 2/60', 1]);
    expect(p.firstChild).toBe(first);

    const n = signal(3), show = signal(true);
    const r2 = env.mount(() => <p><b>x</b>{n.get()} items{show.get() ? <i>!</i> : null} left</p>);
    expect(r2.container.querySelector('p')!.textContent).toBe('x3 items! left');
    n.set(4); show.set(false); flush();
    expect(r2.container.querySelector('p')!.textContent).toBe('x4 items left');

    let made = 0;
    const label = signal('L'), withIcon = signal(false);
    const Icon = () => (made++, <svg />);
    const icon = () => (withIcon.get() ? <Icon /> : null);
    const r3 = env.mount(() => <button>{icon()}{label.get()}</button>);
    const btn = r3.container.querySelector('button')!;
    expect(btn.textContent).toBe('L');
    withIcon.set(true); flush(); expect(btn.querySelector('svg')).not.toBeNull();
    const before = made;
    label.set('M'); flush();
    expect([btn.textContent, made]).toEqual(['M', before]);
    expect(btn.firstChild).toBe(btn.querySelector('svg'));

    const Box = (props: { children?: JSX.Element }) => <span>Save {props.children}</span>;
    expect(html(env.mount(() => <Box><b>now</b></Box>).container.querySelector('span')!)).toBe('Save <b>now</b>');

    const fn = signal(1), Frag = () => <>Count {fn.get()}</>;
    const fdiv = env.mount(() => <div><Frag /></div>).container.querySelector('div')!;
    expect([fdiv.textContent, [...fdiv.childNodes].filter((x) => x.nodeType === 3 && (x as Text).data).length]).toEqual(['Count 1', 1]);
    fn.set(2); flush(); expect(fdiv.textContent).toBe('Count 2');

    const active = signal(true);
    const badge = () => Object.assign(document.createElement('strong'), { textContent: 'live' });
    const r6 = env.mount(() => {
      const host = document.createElement('p');
      run(host.appendChild(document.createTextNode('')), [() => (active.get() ? 'on' : 'off'), ': ', () => (active.get() ? badge() : 'idle')]);
      return host;
    });
    flush(); expect([r6.container.textContent, r6.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
    active.set(false); flush(); expect([r6.container.textContent, r6.container.querySelector('strong')]).toEqual(['off: idle', null]);
    active.set(true); flush(); expect([r6.container.textContent, r6.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
  });
});

describe('attributes, classes, styles & spreads', () => {
  it('handles attribute/property semantics, class/clsx/class: directives, dropped keys, and empty-string keys', () => {
    const v = signal<boolean | undefined>(false);
    const { container } = env.mount(() => (
      <div>
        <button aria-expanded={v.get()} disabled={v.get()} title={v.get() ? 'on' : undefined} tabindex={v.get() ? 0 : -1} />
        <input class="sc" spellcheck={false} aria-hidden={true} disabled={false} />
        <input class="ind" type="checkbox" indeterminate={true} />
        <input class="chk" type="checkbox" checked={true} />
        <input class="dv" defaultValue="dv" />
        <video muted />
      </div>
    ));
    const b = container.querySelector('button')!;
    expect([b.getAttribute('aria-expanded'), b.disabled, b.hasAttribute('title'), b.getAttribute('tabindex')]).toEqual(['false', false, false, '-1']);
    v.set(true); flush();
    expect([b.getAttribute('aria-expanded'), b.disabled, b.title, b.getAttribute('tabindex')]).toEqual(['true', true, 'on', '0']);
    v.set(undefined); flush(); expect(b.hasAttribute('aria-expanded')).toBe(false);

    const sc = container.querySelector<HTMLInputElement>('.sc')!;
    expect([sc.getAttribute('spellcheck'), sc.getAttribute('aria-hidden'), sc.hasAttribute('disabled')]).toEqual(['false', 'true', false]);
    expect([
      container.querySelector<HTMLInputElement>('.ind')!.indeterminate,
      container.querySelector<HTMLInputElement>('.chk')!.checked,
      container.querySelector<HTMLInputElement>('.dv')!.defaultValue,
      container.querySelector<HTMLInputElement>('.dv')!.hasAttribute('defaultvalue'),
      container.querySelector('video')!.muted,
    ]).toEqual([true, true, 'dv', false, true]);

    const on = signal(false), k = signal<string | string[]>('a b');
    const rCls = env.mount(() => <div><span class="s" class:on={on.get()} /><i class={k.get()} class:on={on.get()} /></div>);
    const [s, i] = [rCls.container.querySelector('span')!, rCls.container.querySelector('i')!];
    expect([s.className, i.className]).toEqual(['s', 'a b']);
    on.set(true); flush(); expect([s.className, i.className]).toEqual(['s on', 'a b on']);
    k.set(['c', 'd']); flush(); expect(i.className).toBe('c d on');

    const dirs1 = signal<Record<string, unknown> | undefined>({ a: true, b: true }), el1 = document.createElement('div');
    env.root(() => className(el1, () => 'base', undefined, () => dirs1.get() as Record<string, unknown>));
    expect([el1.classList.contains('base'), el1.classList.contains('a'), el1.classList.contains('b')]).toEqual([true, true, true]);
    dirs1.set({ a: true }); flush(); expect([el1.classList.contains('a'), el1.classList.contains('b')]).toEqual([true, false]);
    dirs1.set(undefined); flush(); expect([el1.classList.contains('base'), el1.classList.contains('a')]).toEqual([true, false]);

    const dirs2 = signal<Record<string, unknown> | undefined>({ active: false }), el2 = document.createElement('div');
    env.root(() => className(el2, () => 'base active', 'fw-s', () => dirs2.get() as Record<string, unknown>));
    expect([el2.classList.contains('base'), el2.classList.contains('active')]).toEqual([true, false]);
    dirs2.set({}); flush(); expect([el2.classList.contains('active'), el2.classList.contains('fw-s')]).toEqual([true, true]);
    dirs2.set({ active: false }); flush(); expect(el2.classList.contains('active')).toBe(false);
    dirs2.set({ active: true }); flush(); expect(el2.classList.contains('active')).toBe(true);
    dirs2.set(undefined); flush(); expect([el2.classList.contains('active'), el2.classList.contains('base')]).toEqual([true, true]);

    expect([
      toClass('alpha beta', undefined, { '': false, alpha: false }),
      toClass('alpha', 'fw-s', { '': false }),
      toClass('alpha', undefined, { '': true }),
      toClass('solo', undefined, { '': 0 }),
    ]).toEqual(['beta', 'alpha fw-s', 'alpha', 'solo']);
  });

  it('handles style strings/objects/directives, nullish/0/empty values, !important overlap, and shorthand/longhand cascade', () => {
    const top = signal<string | number | undefined | null>(3), c = signal('red'), width = signal<string | undefined>('12px');
    const staticFlag = false, staticOn = true, staticOpacity = 0, staticEmpty = '';
    const strStyle = signal('color: green'), objActive = signal(true), padVal = signal<string | undefined>('12px');
    const { container } = env.mount(() => (
      <div>
        <p style="color: blue" style:top={top.get() === undefined ? undefined : `${top.get()}px`} />
        <i style={{ color: c.get(), '--x': '2px', top: '9px' }} style:top={top.get() === 3 ? '2px' : '5px'} />
        <span class="base" class:base={staticFlag} class:on={staticOn} style:top={top.get() === 3 ? undefined : top.get()} style:width={width.get()} />
        <span style:color="red" style:opacity={staticOpacity} style:margin={staticEmpty} />
        <em style:top={top.get() === 3 ? undefined : top.get()} />
        <b style={strStyle.get()} style:left="1px" />
        <div class="box" style={objActive.get() ? { color: 'red', paddingLeft: padVal.get() } : ''} />
      </div>
    ));
    const p = container.querySelector('p')!, i = container.querySelector('i')!, [s1, s2] = container.querySelectorAll('span');
    const em = container.querySelector('em')!, b = container.querySelector('b')!, box = container.querySelector<HTMLDivElement>('.box')!;
    expect([p.style.color, p.style.top, i.style.getPropertyValue('--x'), i.style.color, i.style.top]).toEqual(['blue', '3px', '2px', 'red', '2px']);
    expect([s1!.className, s1!.style.top, s1!.style.width, em.hasAttribute('style')]).toEqual(['on', '', '12px', false]);
    expect([s2!.style.color, s2!.style.opacity, s2!.style.margin, box.style.color, box.style.paddingLeft]).toEqual(['red', '0', '', 'red', '12px']);

    top.set(0); c.set('blue'); width.set(''); strStyle.set('color: navy'); padVal.set(''); flush();
    expect([i.style.color, i.style.top, s1!.style.top, s1!.style.width, em.style.top]).toEqual(['blue', '5px', '0px', '', '0px']);
    expect([b.style.color, b.style.left, box.style.paddingLeft, box.style.color]).toEqual(['navy', '1px', '', 'red']);

    top.set(undefined); objActive.set(false); flush();
    expect([p.style.top, s1!.style.top, em.style.top, box.style.color]).toEqual(['', '', '', '']);
    objActive.set(true); padVal.set('8px'); flush();
    expect([box.style.color, box.style.paddingLeft]).toEqual(['red', '8px']);

    const existing = document.createElement('div'); existing.setAttribute('style', 'color: red');
    setStyle(existing, undefined, undefined, undefined); expect(existing.hasAttribute('style')).toBe(false);

    const baseDir = signal<Record<string, unknown> | undefined>(undefined), baseEl = document.createElement('div');
    env.root(() => bindStyle(baseEl, () => 'color: red; top: 4px', () => baseDir.get() as Record<string, unknown>));
    expect([baseEl.style.color, baseEl.style.top]).toEqual(['red', '4px']);
    baseDir.set({ color: null, top: '' }); flush(); expect([baseEl.style.color, baseEl.style.top]).toEqual(['', '']);

    const active = signal(true), imp = signal<string | null>('blue'), impEl = document.createElement('div');
    env.root(() => bindStyle(impEl, () => (active.get() ? { color: 'red', paddingLeft: '6px' } : ''), undefined, () => ({ color: imp.get() })));
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.paddingLeft]).toEqual(['blue', 'important', '6px']);
    active.set(false); flush(); expect([impEl.style.paddingLeft, impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color')]).toEqual(['', 'blue', 'important']);
    active.set(true); flush(); imp.set(null); flush(); expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color')]).toEqual(['red', '']);

    const pad = signal('10px'), left = signal('2px'), cascEl = document.createElement('div');
    env.root(() => bindStyle(cascEl, () => ({ paddingLeft: '4px' }), undefined, () => ({ padding: pad.get(), 'padding-left': left.get() })));
    expect([cascEl.style.getPropertyValue('padding-left'), cascEl.style.getPropertyPriority('padding-left')]).toEqual(['2px', 'important']);
    pad.set('20px'); left.set('8px'); flush();
    expect([cascEl.style.getPropertyValue('padding-top'), cascEl.style.getPropertyValue('padding-left'), cascEl.style.getPropertyPriority('padding-left')]).toEqual(['20px', '8px', 'important']);

    // Shorthand/longhand and !important transitions across reactive style updates.
    const obj = signal<Record<string, string | null>>({ margin: '10px', marginLeft: '2px' });
    const elA = env.mount(() => <div style={obj.get()} />).container.firstElementChild as HTMLDivElement;
    expect([elA.style.marginTop, elA.style.marginLeft]).toEqual(['10px', '2px']);
    obj.set({ margin: '20px', marginLeft: null }); flush();
    expect([elA.style.marginTop, elA.style.marginRight, elA.style.marginLeft]).toEqual(['20px', '20px', '']);

    const omitObj = signal<Record<string, string>>({ margin: '10px', marginLeft: '2px' });
    const elB = env.mount(() => <div style={omitObj.get()} />).container.firstElementChild as HTMLDivElement;
    omitObj.set({ margin: '20px' }); flush();
    expect([elB.style.marginTop, elB.style.marginRight, elB.style.marginLeft]).toEqual(['20px', '20px', '']);

    const normal1 = signal<Record<string, string>>({ margin: '10px' }), imp1 = signal<Record<string, string | null>>({}), impEl1 = document.createElement('div');
    env.root(() => bindStyle(impEl1, '', () => normal1.get(), () => imp1.get()));
    imp1.set({ 'margin-left': '2px' }); flush();
    expect([impEl1.style.getPropertyValue('margin-top'), impEl1.style.getPropertyValue('margin-left'), impEl1.style.getPropertyPriority('margin-left')]).toEqual(['10px', '2px', 'important']);
    normal1.set({ margin: '20px' }); imp1.set({ 'margin-left': null }); flush();
    expect([impEl1.style.getPropertyValue('margin-top'), impEl1.style.getPropertyValue('margin-left'), impEl1.style.getPropertyPriority('margin-left')]).toEqual(['20px', '20px', '']);

    const normal2 = signal<Record<string, string>>({}), imp2 = signal<Record<string, string | null>>({ margin: '10px' }), impEl2 = document.createElement('div');
    env.root(() => bindStyle(impEl2, '', () => normal2.get(), () => imp2.get()));
    expect([impEl2.style.getPropertyValue('margin-top'), impEl2.style.getPropertyPriority('margin-top'), impEl2.style.getPropertyValue('margin-left')]).toEqual(['10px', 'important', '10px']);
    normal2.set({ 'margin-left': '8px' }); imp2.set({ margin: null }); flush();
    expect([impEl2.style.getPropertyValue('margin-top'), impEl2.style.getPropertyValue('margin-left'), impEl2.style.getPropertyPriority('margin-left')]).toEqual(['', '8px', '']);
  });

  it('handles reactive spreads, listeners, camelCase events, xlink, typed options, class/boolean cleanup, and no-op className skips', () => {
    const extra = signal<Record<string, unknown>>({ title: 'a', 'data-x': 1 }), click = vi.fn();
    const b = env.mount(() => <button class="base" {...extra.get()} onclick={click} />).container.querySelector('button')!;
    expect([b.title, b.getAttribute('data-x'), b.className]).toEqual(['a', '1', 'base']);
    extra.set({ class: 'other', 'aria-label': 'L' }); flush();
    expect([b.hasAttribute('title'), b.getAttribute('aria-label')]).toEqual([false, 'L']);
    b.click(); expect(click).toHaveBeenCalledOnce();

    const h = vi.fn(), h2 = vi.fn(), fp = signal<Record<string, unknown>>({ onfocus: h, title: 'one' });
    const r2 = env.mount(() => <input {...fp.get()} />), input = r2.container.querySelector('input')!;
    const focus = () => input.dispatchEvent(new FocusEvent('focus'));
    focus();
    fp.set({ onfocus: h, title: 'two' }); flush(); expect(input.title).toBe('two'); focus(); expect(h).toHaveBeenCalledTimes(2);
    fp.set({ onfocus: h2, title: 'two' }); flush(); focus(); expect([h.mock.calls.length, h2.mock.calls.length]).toEqual([2, 1]);
    fp.set({ title: 'three' }); flush(); focus(); expect(h2).toHaveBeenCalledTimes(1);
    fp.set({ onfocus: h, title: 'three' }); flush(); focus(); expect(h).toHaveBeenCalledTimes(3);
    r2.unmount(); focus(); expect([h.mock.calls.length, h2.mock.calls.length]).toEqual([3, 1]);

    const got = vi.fn(), lost = vi.fn();
    const dCap = env.mount(() => <div {...{ ongotpointercapture: got, onlostpointercapture: lost }} />).container.querySelector('div')!;
    dCap.dispatchEvent(new Event('gotpointercapture')); dCap.dispatchEvent(new Event('lostpointercapture'));
    expect([got.mock.calls.length, lost.mock.calls.length]).toEqual([1, 1]);

    const cp = signal<Record<string, unknown>>({ class: 'old', title: 't' }), active = signal(true), el = document.createElement('div');
    env.root(() => spread(el, () => cp.get(), 'fw-scope', () => ({ active: active.get() })));
    expect(el.className).toBe('old fw-scope active');
    cp.set({ title: 't' }); flush(); expect(el.className).toBe('fw-scope active');
    cp.set({ class: 'new' }); flush(); expect(el.className).toBe('new fw-scope active');
    cp.set({}); active.set(false); flush(); expect(el.className).toBe('fw-scope');
    const bare = document.createElement('div'), p2 = signal<Record<string, unknown>>({ class: 'old' });
    env.root(() => spread(bare, () => p2.get())); p2.set({}); flush(); expect(bare.hasAttribute('class')).toBe(false);

    const np = signal<Record<string, unknown> | null | undefined>(null), styleEl = document.createElement('div');
    env.root(() => spread(styleEl, () => np.get() as Record<string, unknown>, undefined, undefined, () => ({ color: 'red' })));
    flush(); expect(styleEl.style.color).toBe('red');
    np.set(undefined); flush(); expect(styleEl.style.color).toBe('red');
    np.set({ style: 'display: flex' }); flush(); expect([styleEl.style.display, styleEl.style.color]).toEqual(['flex', 'red']);

    const clicks: string[] = [], scrolls: number[] = [], custom: string[] = [];
    const evProps = signal<Record<string, unknown>>({ onclick: () => clicks.push('lower'), onScroll: () => scrolls.push(1), onValueChanged: () => custom.push('changed') });
    const r4 = env.mount(() => <button {...evProps.get()}>go</button>), evBtn = r4.container.querySelector('button')!;
    const fireAll = () => { evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); evBtn.dispatchEvent(new Event('scroll')); evBtn.dispatchEvent(new CustomEvent('ValueChanged')); };
    fireAll(); expect([clicks, scrolls, custom]).toEqual([['lower'], [1], ['changed']]);
    evProps.set({ onClick: () => clicks.push('camel') }); flush(); fireAll();
    expect([clicks, scrolls, custom]).toEqual([['lower', 'camel'], [1], ['changed']]);
    const local = () => clicks.push('local');
    evProps.set({ onclick: local, onClick: () => clicks.push('ext') }); flush(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    evProps.set({ onclick: local }); flush(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(clicks).toEqual(['lower', 'camel', 'ext', 'local']);
    r4.unmount(); evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(clicks).toEqual(['lower', 'camel', 'ext', 'local']);

    const XLINK_NS = 'http://www.w3.org/1999/xlink';
    const useEl = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    setAttribute(useEl, 'xlink:href', '#icon-a'); expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-a');
    setAttribute(useEl, 'xlink:href', null); expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);
    const xp = signal<Record<string, unknown>>({ 'xlink:href': '#icon-b' }), useEl2 = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    env.root(() => spread(useEl2, () => xp.get())); expect(useEl2.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-b');
    xp.set({}); flush(); expect(useEl2.hasAttributeNS(XLINK_NS, 'href')).toBe(false);

    const delEl = document.createElement('button') as HTMLButtonElement & { $$click?: unknown };
    const h1 = vi.fn(), hOther = vi.fn();
    const stop1 = env.root(() => spread(delEl, () => ({ onclick: h1, on: 'yes' })));
    expect([delEl.$$click, delEl.getAttribute('on')]).toEqual([h1, 'yes']);
    stop1(); expect(delEl.$$click).toBeUndefined();
    const stop2 = env.root(() => spread(delEl, () => ({ onclick: h1 })));
    delEl.$$click = hOther; stop2(); expect(delEl.$$click).toBe(hOther);

    // Spread hardening: no className rewrite on unrelated/directive updates; dropped class: & booleans cleaned.
    const tSig = signal('a'), onSig = signal(true), sEl = document.createElement('div');
    const writes = env.spyPropWrites(sEl, 'className', Element.prototype);
    env.root(() => spread(sEl, () => ({ class: 'base', title: tSig.get() }), 'fw-test', () => ({ on: onSig.get() })));
    flush(); expect(sEl.className).toBe('base fw-test on');
    const initWrites = writes.length;
    tSig.set('b'); flush(); expect([sEl.getAttribute('title'), writes.length]).toEqual(['b', initWrites]);
    onSig.set(false); flush(); expect([sEl.classList.contains('on'), writes.length]).toEqual([false, initWrites]);

    const chkIn = Object.assign(document.createElement('input'), { type: 'checkbox' });
    const pSig = signal<Record<string, unknown>>({ class: 'base active', indeterminate: true, disabled: true });
    const dSig = signal<Record<string, unknown> | undefined>({ active: true, extra: true });
    env.root(() => spread(chkIn, () => pSig.get(), 'fw-s', () => dSig.get()));
    flush(); expect([chkIn.indeterminate, chkIn.disabled, chkIn.classList.contains('active'), chkIn.classList.contains('extra')]).toEqual([true, true, true, true]);
    dSig.set({}); pSig.set({ class: 'base active' }); flush();
    expect([chkIn.indeterminate, chkIn.disabled, chkIn.classList.contains('extra'), chkIn.classList.contains('active'), chkIn.classList.contains('fw-s')]).toEqual([false, false, false, true, true]);

    const bare2 = document.createElement('div'), bDirs = signal<Record<string, unknown> | undefined>({ active: true });
    env.root(() => spread(bare2, () => ({}), undefined, () => bDirs.get()));
    flush(); expect(bare2.classList.contains('active')).toBe(true);
    bDirs.set(undefined); flush(); expect([bare2.classList.contains('active'), bare2.hasAttribute('class')]).toEqual([false, false]);

    // Typed <option value={1}> direct and spread.
    const one = signal<number>(1), many = signal<number[]>([1]), optExtra = { title: 'opt' };
    const rOpt = env.mount(() => (
      <div>
        <select bind:value={one}><option value={0}>zero</option><option value={1}>one</option></select>
        <select value={1}><option value={0}>zero</option><option value={1}>one</option></select>
        <select bind:value={one}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select>
        <select multiple bind:value={many}><option {...optExtra} value={0}>zero</option><option {...optExtra} value={1}>one</option></select>
      </div>
    ));
    flush();
    const [bound, oneWay, spSingle, spMulti] = rOpt.container.querySelectorAll('select');
    expect([bound!.selectedIndex, oneWay!.selectedIndex, spSingle!.selectedIndex]).toEqual([1, 1, 1]);
    expect([...spMulti!.options].map((o) => o.selected)).toEqual([false, true]);
    bound!.selectedIndex = 0; bound!.dispatchEvent(new Event('change')); expect(one.get()).toBe(0);

    const pOpt = signal<Record<string, unknown>>({ value: 1 });
    const opt = env.mount(() => <select><option {...pOpt.get()}>one</option></select>).container.querySelector('option')! as HTMLOptionElement & { __value?: unknown };
    expect([opt.__value, opt.value]).toEqual([1, '1']);
    pOpt.set({}); flush(); expect([opt.__value, opt.value]).toEqual([undefined, '']);
  });
});

describe('events, SVG, components & multi-root delegation', () => {
  it('handles delegated, direct, capture, reactive handler props, SVG namespace, components, Dynamic, memoized props, and disposal', () => {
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
    expect([svg.namespaceURI, svg.querySelector('path')!.namespaceURI, svg.querySelector('path')!.getAttribute('class'), svg.querySelector('circle')!.namespaceURI]).toEqual([NS, NS, 'l', NS]);
    show.set(false); flush(); expect(svg.querySelector('line')!.namespaceURI).toBe(NS);

    const label = signal('a'), Box = (p: { label: string; children?: JSX.Element }) => <div><b>{p.label}</b>{p.children}</div>;
    const rBox = env.mount(() => <Box label={label.get()}><i>kid</i></Box>);
    expect(html(rBox.container)).toBe('<div><b>a</b><i>kid</i></div>');
    const kid = rBox.container.querySelector('i');
    label.set('b'); flush(); expect(html(rBox.container)).toBe('<div><b>b</b><i>kid</i></div>'); expect(rBox.container.querySelector('i')).toBe(kid);

    const v = signal(1), [mine, rest] = splitProps(mergeProps({ get a() { return v.get(); }, b: 2 }, { c: 3 }), ['a']);
    expect([mine.a, Object.keys(rest).sort()]).toEqual([1, ['b', 'c']]);
    v.set(5); expect(mine.a).toBe(5);

    const open = signal(false), Toggle = (p: { open: boolean }) => <button onclick={() => (p.open = !p.open)}>{String(p.open)}</button>;
    const rToggle = env.mount(() => <Toggle bind:open={open} />);
    rToggle.container.querySelector('button')!.click(); flush(); expect([open.get(), rToggle.container.textContent]).toEqual([true, 'true']);

    const tag = signal<string>('h2'), rDyn = env.mount(() => <Dynamic component={tag.get()} class="t" id="x">hi</Dynamic>);
    expect(rDyn.container.querySelector('h2#x.t')!.textContent).toBe('hi');
    tag.set('h3'); flush(); expect(rDyn.container.querySelector('h3#x.t')).not.toBeNull();

    const phase = signal<'idle' | 'busy' | 'error'>('idle'), runs: (string | null)[] = [];
    const MemoChild = (props: { src: string | null }) => (effect(() => void runs.push(props.src)), null);
    env.mount(() => <MemoChild src={phase.get() === 'error' ? null : 'a.png'} />);
    flush(); phase.set('busy'); flush(); phase.set('error'); flush(); expect(runs).toEqual(['a.png', null]);

    const cleanup = vi.fn(), s: Signal<number> = signal(0), Disp = () => (onCleanup(cleanup), <i>{s.get()}</i>);
    env.mount(() => <Disp />).unmount();
    expect(cleanup).toHaveBeenCalledOnce(); expect((s as unknown as { _targets: unknown })._targets).toBeUndefined();
  });

  it('delegates without timers/microtasks, handles detached/sibling/nested/re-entrant/throwing/multi-root dispatches and render() throws', async () => {
    const timeoutSpy = env.spyOn(globalThis, 'setTimeout'), microtaskSpy = env.spyOn(globalThis, 'queueMicrotask');
    let calls = 0;
    const btn = env.mount(() => <button onclick={() => calls++}>go</button>).container.querySelector('button')!;
    const ev = new MouseEvent('click', { bubbles: true });
    btn.dispatchEvent(ev); btn.dispatchEvent(ev); await Promise.resolve(); btn.dispatchEvent(ev);
    expect(calls).toBe(3);
    const sealedAfter = new MouseEvent('click', { bubbles: true });
    btn.dispatchEvent(sealedAfter); Object.seal(sealedAfter); btn.dispatchEvent(ev);
    expect([calls, timeoutSpy.mock.calls.length, microtaskSpy.mock.calls.length]).toEqual([5, 0, 0]);
    env.resetSubcase();

    const detached = document.createElement('div');
    let detachedCalls = 0;
    env.mount(() => <button onclick={() => detachedCalls++}>detached</button>, detached);
    const dev = new MouseEvent('click', { bubbles: true });
    detached.querySelector('button')!.dispatchEvent(dev); detached.querySelector('button')!.dispatchEvent(dev);
    expect(detachedCalls).toBe(2);

    const root1El = env.bodyDiv(), root2El = env.bodyDiv();
    const cap1 = captureClickListener(root1El, HTMLElement.prototype), cap2 = captureClickListener(root2El, HTMLElement.prototype);
    let c1 = 0, c2 = 0;
    try { env.mount(() => <button onclick={() => c1++}>one</button>, root1El); env.mount(() => <button onclick={() => c2++}>two</button>, root2El); }
    finally { cap1.restore(); cap2.restore(); }
    const b1 = root1El.querySelector('button')!, b2 = root2El.querySelector('button')!;
    let activePath: EventTarget[] = [b1, root1El, document.body, document.documentElement, document, window];
    const reused = syntheticClick(b1, () => activePath);
    cap1.get()!.call(root1El, reused); cap1.get()!.call(root1El, reused); expect(c1).toBe(2);
    activePath = [b2, root2El, document.body, document.documentElement, document, window];
    (reused as unknown as { target: EventTarget }).target = b2;
    cap2.get()!.call(root2El, reused); expect(c2).toBe(1);

    const defSpy = env.spyOn(Object, 'defineProperty');
    const ctCalls = (e: Event) => defSpy.mock.calls.filter(([obj, prop]) => obj === e && prop === 'currentTarget').length;
    const seen: string[] = [], disabledClicks = vi.fn();
    const rCt = env.mount(() => (
      <section>
        <p><em id="plain">no handler</em></p>
        <div onclick={(e) => seen.push(`div:${(e.currentTarget as Element).tagName}`)}>
          <button onclick={(e) => seen.push(`button:${(e.currentTarget as Element).tagName}`)}><span id="handled">hit</span></button>
        </div>
        <button disabled onclick={disabledClicks}><span id="disabled">off</span></button>
      </section>
    ));
    defSpy.mockClear(); const plainEv = new MouseEvent('click', { bubbles: true }); rCt.container.querySelector('#plain')!.dispatchEvent(plainEv); expect(ctCalls(plainEv)).toBe(0);
    defSpy.mockClear(); const handledEv = new MouseEvent('click', { bubbles: true }); rCt.container.querySelector('#handled')!.dispatchEvent(handledEv);
    expect([seen, ctCalls(handledEv), Object.getOwnPropertyDescriptor(handledEv, 'currentTarget')]).toEqual([['button:BUTTON', 'div:DIV'], 1, undefined]);
    defSpy.mockClear(); const disabledEv = new MouseEvent('click', { bubbles: true }); rCt.container.querySelector('#disabled')!.dispatchEvent(disabledEv);
    expect([disabledClicks.mock.calls.length, ctCalls(disabledEv)]).toEqual([0, 0]);
    env.resetSubcase();

    const errSeen: string[] = [];
    const rErr = env.mount(() => (
      <div onclick={(e) => errSeen.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button id="throws" onclick={(e) => { errSeen.push(`btn:${(e.currentTarget as Element).tagName}`); throw new Error('boom'); }}>err</button>
      </div>
    ));
    const errEv = new MouseEvent('click', { bubbles: true });
    expect(() => rErr.container.querySelector('#throws')!.dispatchEvent(errEv)).toThrow('boom');
    expect([errSeen, Object.getOwnPropertyDescriptor(errEv, 'currentTarget')]).toEqual([['btn:BUTTON', 'div:DIV'], undefined]);
    errSeen.length = 0;
    const locked = new MouseEvent('click', { bubbles: true });
    Object.defineProperty(locked, 'currentTarget', { value: null, configurable: false });
    expect(() => rErr.container.querySelector('#throws')!.dispatchEvent(locked)).toThrow(TypeError);
    expect(errSeen).toEqual([]);

    const log: string[] = [];
    let otherBtn!: HTMLButtonElement;
    const rRe = env.mount(() => (
      <div onclick={(e) => log.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button id="first" onclick={(e) => { log.push(`first-before:${(e.currentTarget as Element).id}`); otherBtn.click(); log.push(`first-after:${(e.currentTarget as Element).id}`); }}>first</button>
        <button id="second" ref={(el) => (otherBtn = el as HTMLButtonElement)} onclick={(e) => { log.push(`second:${(e.currentTarget as Element).id}`); e.stopPropagation(); }}>second</button>
      </div>
    ));
    rRe.container.querySelector<HTMLButtonElement>('#first')!.click();
    expect(log).toEqual(['first-before:first', 'second:second', 'first-after:first', 'div:DIV']);

    const nestedLog: string[] = [];
    let innerMount!: HTMLDivElement;
    env.mount(() => <div id="outer" onclick={(e) => nestedLog.push(`outer:${(e.currentTarget as Element).id}`)}><div ref={(el) => (innerMount = el as HTMLDivElement)} /></div>);
    env.mount(() => (
      <div id="inner">
        <button id="bubble" onclick={(e) => nestedLog.push(`inner:${(e.currentTarget as Element).id}`)}>bubble</button>
        <button id="stop" onclick={(e) => { nestedLog.push(`stop:${(e.currentTarget as Element).id}`); e.stopPropagation(); }}>stop</button>
      </div>
    ), innerMount);
    innerMount.querySelector<HTMLButtonElement>('#bubble')!.click();
    innerMount.querySelector<HTMLButtonElement>('#stop')!.click();
    expect(nestedLog).toEqual(['inner:bubble', 'outer:outer', 'stop:stop']);

    // Microtask checkpoint between root and document listeners does not double-fire.
    env.resetSubcase();
    const rootEl = env.bodyDiv(), capRoot = captureClickListener(rootEl, HTMLElement.prototype), capDoc = captureClickListener(document, Document.prototype);
    let mCalls = 0;
    try { env.mount(() => <button onclick={() => mCalls++}>trusted</button>, rootEl); } finally { capRoot.restore(); capDoc.restore(); }
    expect(capRoot.get()).toBeTypeOf('function'); expect(capDoc.get()).toBeTypeOf('function');
    const tBtn = rootEl.querySelector('button')!, tPath = [tBtn, rootEl, document.body, document.documentElement, document, window];
    const trusted = syntheticClick(tBtn, () => tPath);
    capRoot.get()!.call(rootEl, trusted); expect(mCalls).toBe(1);
    await Promise.resolve(); capDoc.get()!.call(document, trusted); expect(mCalls).toBe(1);

    // Co-mounted roots, idempotent undo, and render() throw anchor cleanup.
    const shared = env.bodyDiv();
    let clicksA = 0, clicksB = 0, dblClicksA = 0;
    env.mount(() => <button id="a" onclick={() => clicksA++}>A</button>, shared);
    const mb = env.mount(() => <button id="b" onclick={() => clicksB++}>B</button>, shared);
    shared.querySelector<HTMLButtonElement>('#a')!.click(); shared.querySelector<HTMLButtonElement>('#b')!.click();
    expect([clicksA, clicksB]).toEqual([1, 1]);
    mb.unmount(); mb.unmount();
    const btnA = shared.querySelector<HTMLButtonElement>('#a')!;
    btnA.click(); expect(clicksA).toBe(2);
    setDelegated(btnA, 'dblclick', () => dblClicksA++); delegateEvents(['dblclick']);
    btnA.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })); expect(dblClicksA).toBe(1);

    const sr1 = env.bodyDiv(), sr2 = env.bodyDiv();
    const undo1 = delegateRoot(sr1), undo2 = env.defer(delegateRoot(sr2));
    let hits = 0;
    const sBtn = sr2.appendChild(document.createElement('button'));
    setDelegated(sBtn, 'click', () => hits++);
    undo1(); undo1(); undo1(); sBtn.dispatchEvent(new MouseEvent('click', { bubbles: true })); expect(hits).toBe(1);
    undo2();

    const host = document.createElement('div');
    expect(() => rawRender(() => { throw new Error('render-boom'); }, host)).toThrow('render-boom');
    expect(host.childNodes).toHaveLength(0);
  });
});
