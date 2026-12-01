// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { Dynamic, effect, flush, For, mergeProps, onCleanup, signal, splitProps, type Signal } from 'fw';
import { bindStyle, className, setAttribute, spread } from 'fw/internal';
import { insert, setStyle, toClass } from './dom';
import { run } from './text';
import { expectSameNodes, html, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('templates, text & insert', () => {
  it('renders static HTML, reactive text (reusing node), JSX whitespace, entities, and fragments', () => {
    const n = signal(1);
    const r1 = env.mount(() => <p class="a">Count: {n.get()} items</p>);
    expect(html(r1.container)).toBe('<p class="a">Count: 1 items</p>');
    const textNode = r1.container.querySelector('p')!.childNodes[1];
    n.set(2);
    flush();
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
    expect(r3.container.querySelector('p')!.title).toBe('a & b');
    expect(r3.container.querySelector('p')!.textContent).toBe('x\u00a0y < z');

    const m = signal(1);
    const Pair = (p: { n: number }) => (
      <>
        <i>{p.n}</i>
        {p.n + 1}
      </>
    );
    const r4 = env.mount(() => <div><Pair n={m.get()} /></div>);
    expect(html(r4.container.firstElementChild!)).toBe('<i>1</i>2');
    const i = r4.container.querySelector('i');
    m.set(5);
    flush();
    expect(html(r4.container.firstElementChild!)).toBe('<i>5</i>6');
    expect(r4.container.querySelector('i')).toBe(i);
  });

  it('inserts nodes, arrays, and nothing while preserving sibling positions and adjacent dynamic order', () => {
    const v = signal<unknown>('x');
    const r1 = env.mount(() => (
      <div>
        <span>a</span>
        {v.get() as JSX.Element}
        <span>b</span>
      </div>
    ));
    const div = r1.container.firstElementChild!;
    for (const [value, expected] of [
      [null, '<span>a</span><span>b</span>'],
      [['p', 'q'], '<span>a</span>pq<span>b</span>'],
      [document.createElement('hr'), '<span>a</span><hr><span>b</span>'],
      [false, '<span>a</span><span>b</span>'],
      [7, '<span>a</span>7<span>b</span>'],
    ] as [unknown, string][]) {
      v.set(value);
      flush();
      expect(html(div)).toBe(expected);
    }

    const a = signal('a');
    const b = signal('b');
    const r2 = env.mount(() => <p>{a.get()}{b.get()}</p>);
    for (const step of [() => a.set('A'), () => b.set('B'), () => a.set(''), () => a.set('x')]) {
      step();
      flush();
    }
    expect(r2.container.textContent).toBe('xB');
  });

  it('respects markers for non-array current values and tolerates detached/moved markers', () => {
    const parent = document.createElement('div');
    const lead = document.createElement('i');
    const marker = document.createComment('end');
    parent.append(lead, marker);

    const node = document.createElement('span');
    node.textContent = 'x';
    insert(parent, node, marker, null);
    expectSameNodes([...parent.childNodes], [lead, node, marker]);

    const node2 = document.createElement('b');
    node2.textContent = 'y';
    insert(parent, node2, marker, node);
    expectSameNodes([...parent.childNodes], [lead, node2, marker]);

    // appendNodes with detached marker.
    const hostAppend = document.createElement('div');
    const first = document.createElement('span');
    first.textContent = 'appended';
    env.root(() => insert(hostAppend, () => [first], document.createComment('detached')));
    expect(() => flush()).not.toThrow();
    expect(hostAppend.querySelector('span')?.textContent).toBe('appended');

    // cleanChildren when both rendered node was removed and marker was reparented/detached.
    const hostA = document.createElement('div');
    const hostB = document.createElement('div');
    const m = hostA.appendChild(document.createComment('end'));
    const val = signal<Node | string | null>(document.createElement('span'));
    env.root(() => insert(hostA, () => val.get(), m));
    flush();
    const initialSpan = hostA.querySelector('span')!;
    expect(initialSpan).toBeTruthy();
    initialSpan.remove();
    hostB.appendChild(m);
    expect(() => { val.set('replacement'); flush(); }).not.toThrow();
    expect(hostA.textContent).toBe('replacement');
    m.remove();
    expect(() => { val.set(null); flush(); }).not.toThrow();
  });

  it('replaces single-element DocumentFragment arrays cleanly, reads indices once, and handles detached tails', () => {
    const frag = (s: string) => {
      const f = document.createDocumentFragment();
      f.appendChild(document.createTextNode(s));
      return f;
    };
    const items = signal<unknown[]>([frag('old')]);
    const r1 = env.mount(() => <div>{items.get() as JSX.Element}</div>);
    expect(r1.container.firstElementChild!.textContent).toBe('old');
    items.set([frag('new')]);
    flush();
    expect(r1.container.firstElementChild!.textContent).toBe('new');

    let reads = 0;
    const oneShot: unknown[] = [];
    Object.defineProperty(oneShot, 0, {
      enumerable: true,
      get: () => (++reads === 1 ? document.createTextNode('once') : 'twice'),
    });
    oneShot.length = 1;
    items.set(oneShot);
    flush();
    expect(reads).toBe(1);
    expect(r1.container.firstElementChild!.textContent).toBe('once');

    // reconcileArrays keeps insertions before marker when previous tail was detached externally.
    const list = signal(['a', 'b']);
    const r2 = env.mount(() => (
      <div>
        <For each={list.get()} key={(x) => x}>{(item) => <span>{item()}</span>}</For>
        <p class="after">tail</p>
      </div>
    ));
    flush();
    const div = r2.container.querySelector('div')!;
    div.querySelectorAll('span')[1]!.remove();
    list.set(['a', 'b', 'c']);
    flush();
    expect([...div.children].map((c) => c.textContent)).toEqual(['a', 'c', 'tail']);
    div.querySelectorAll('span')[0]!.remove();
    list.set(['c', 'b', 'a']);
    expect(() => flush()).not.toThrow();
    expect(div.lastElementChild?.className).toBe('after');
  });
});

describe('attributes, classes & styles', () => {
  it('follows Svelte attribute/property, spellcheck, aria boolean, and static property-only semantics', () => {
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
    v.set(true);
    flush();
    expect([b.getAttribute('aria-expanded'), b.disabled, b.title, b.getAttribute('tabindex')]).toEqual(['true', true, 'on', '0']);
    v.set(undefined);
    flush();
    expect(b.hasAttribute('aria-expanded')).toBe(false);

    const sc = container.querySelector<HTMLInputElement>('.sc')!;
    expect([sc.getAttribute('spellcheck'), sc.getAttribute('aria-hidden'), sc.hasAttribute('disabled')]).toEqual(['false', 'true', false]);
    expect(container.querySelector<HTMLInputElement>('.ind')!.indeterminate).toBe(true);
    expect(container.querySelector<HTMLInputElement>('.chk')!.checked).toBe(true);
    expect(container.querySelector<HTMLInputElement>('.dv')!.defaultValue).toBe('dv');
    expect(container.querySelector<HTMLInputElement>('.dv')!.hasAttribute('defaultvalue')).toBe(false);
    expect(container.querySelector('video')!.muted).toBe(true);
  });

  it('handles class strings, clsx, class: directives, dropped keys, base restoration, and empty-string directive keys', () => {
    const on = signal(false);
    const k = signal<string | string[]>('a b');
    const { container } = env.mount(() => (
      <div>
        <span class="s" class:on={on.get()} />
        <i class={k.get()} class:on={on.get()} />
      </div>
    ));
    const [s, i] = [container.querySelector('span')!, container.querySelector('i')!];
    expect([s.className, i.className]).toEqual(['s', 'a b']);
    on.set(true);
    flush();
    expect([s.className, i.className]).toEqual(['s on', 'a b on']);
    k.set(['c', 'd']);
    flush();
    expect(i.className).toBe('c d on');

    // Dropping keys & transitioning dirs to undefined removes stale classes and restores base tokens.
    const dirs1 = signal<Record<string, unknown> | undefined>({ a: true, b: true });
    const el1 = document.createElement('div');
    env.root(() => className(el1, () => 'base', undefined, () => dirs1.get() as Record<string, unknown>));
    expect([el1.classList.contains('base'), el1.classList.contains('a'), el1.classList.contains('b')]).toEqual([true, true, true]);
    dirs1.set({ a: true });
    flush();
    expect([el1.classList.contains('a'), el1.classList.contains('b')]).toEqual([true, false]);
    dirs1.set(undefined);
    flush();
    expect([el1.classList.contains('base'), el1.classList.contains('a')]).toEqual([true, false]);

    const dirs2 = signal<Record<string, unknown> | undefined>({ active: false });
    const el2 = document.createElement('div');
    env.root(() => className(el2, () => 'base active', 'fw-s', () => dirs2.get() as Record<string, unknown>));
    expect([el2.classList.contains('base'), el2.classList.contains('active')]).toEqual([true, false]);
    dirs2.set({});
    flush();
    expect([el2.classList.contains('active'), el2.classList.contains('fw-s')]).toEqual([true, true]);
    dirs2.set({ active: false });
    flush();
    expect(el2.classList.contains('active')).toBe(false);
    dirs2.set({ active: true });
    flush();
    expect(el2.classList.contains('active')).toBe(true);
    dirs2.set(undefined);
    flush();
    expect([el2.classList.contains('active'), el2.classList.contains('base')]).toEqual([true, true]);

    // toClass ignores empty-string directive keys.
    expect(toClass('alpha beta', undefined, { '': false, alpha: false })).toBe('beta');
    expect(toClass('alpha', 'fw-s', { '': false })).toBe('alpha fw-s');
    expect(toClass('alpha', undefined, { '': true })).toBe('alpha');
    expect(toClass('solo', undefined, { '': 0 })).toBe('solo');
  });

  it('handles style strings, objects, directives, nullish/0/empty values, !important overlap, and initial undefined', () => {
    const top = signal<string | number | undefined | null>(3);
    const c = signal('red');
    const width = signal<string | undefined>('12px');
    const staticFlag = false, staticOn = true, staticOpacity = 0, staticEmpty = '';
    const strStyle = signal('color: green');
    const objActive = signal(true);
    const padVal = signal<string | undefined>('12px');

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
    const p = container.querySelector('p')!;
    const i = container.querySelector('i')!;
    const [s1, s2] = container.querySelectorAll('span');
    const em = container.querySelector('em')!;
    const b = container.querySelector('b')!;
    const box = container.querySelector<HTMLDivElement>('.box')!;

    expect([p.style.color, p.style.top, i.style.getPropertyValue('--x'), i.style.color, i.style.top]).toEqual(['blue', '3px', '2px', 'red', '2px']);
    expect([s1!.className, s1!.style.top, s1!.style.width, em.hasAttribute('style')]).toEqual(['on', '', '12px', false]);
    expect([s2!.style.color, s2!.style.opacity, s2!.style.margin]).toEqual(['red', '0', '']);
    expect([box.style.color, box.style.paddingLeft]).toEqual(['red', '12px']);

    top.set(0);
    c.set('blue');
    width.set('');
    strStyle.set('color: navy');
    padVal.set('');
    flush();
    expect([i.style.color, i.style.top, s1!.style.top, s1!.style.width, em.style.top]).toEqual(['blue', '5px', '0px', '', '0px']);
    expect([b.style.color, b.style.left, box.style.paddingLeft, box.style.color]).toEqual(['navy', '1px', '', 'red']);

    top.set(undefined);
    objActive.set(false);
    flush();
    expect([p.style.top, s1!.style.top, em.style.top, box.style.color]).toEqual(['', '', '', '']);

    objActive.set(true);
    padVal.set('8px');
    flush();
    expect([box.style.color, box.style.paddingLeft]).toEqual(['red', '8px']);

    // setStyle initial undefined over existing inline style clears attribute.
    const existing = document.createElement('div');
    existing.setAttribute('style', 'color: red');
    setStyle(existing, undefined, undefined, undefined);
    expect(existing.hasAttribute('style')).toBe(false);

    // First application of { color: null } (or '') removes a base inline style property.
    const baseDir = signal<Record<string, unknown> | undefined>(undefined);
    const baseEl = document.createElement('div');
    env.root(() => bindStyle(baseEl, () => 'color: red; top: 4px', () => baseDir.get() as Record<string, unknown>));
    expect([baseEl.style.color, baseEl.style.top]).toEqual(['red', '4px']);
    baseDir.set({ color: null, top: '' });
    flush();
    expect([baseEl.style.color, baseEl.style.top]).toEqual(['', '']);

    // !important preservation and shorthand-before-longhand cascade order.
    const active = signal(true);
    const imp = signal<string | null>('blue');
    const impEl = document.createElement('div');
    env.root(() => bindStyle(impEl, () => (active.get() ? { color: 'red', paddingLeft: '6px' } : ''), undefined, () => ({ color: imp.get() })));
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color'), impEl.style.paddingLeft]).toEqual(['blue', 'important', '6px']);
    active.set(false);
    flush();
    expect([impEl.style.paddingLeft, impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color')]).toEqual(['', 'blue', 'important']);
    active.set(true);
    flush();
    imp.set(null);
    flush();
    expect([impEl.style.getPropertyValue('color'), impEl.style.getPropertyPriority('color')]).toEqual(['red', '']);

    const pad = signal('10px');
    const left = signal('2px');
    const cascEl = document.createElement('div');
    env.root(() => bindStyle(cascEl, () => ({ paddingLeft: '4px' }), undefined, () => ({ padding: pad.get(), 'padding-left': left.get() })));
    expect([cascEl.style.getPropertyValue('padding-left'), cascEl.style.getPropertyPriority('padding-left')]).toEqual(['2px', 'important']);
    pad.set('20px');
    left.set('8px');
    flush();
    expect([cascEl.style.getPropertyValue('padding-top'), cascEl.style.getPropertyValue('padding-left'), cascEl.style.getPropertyPriority('padding-left')]).toEqual(['20px', '8px', 'important']);
  });

  it('preserves shorthand/longhand and !important transitions across reactive style updates', () => {
    // a. Normal reactive style object: explicit longhand null removal after shorthand update.
    const obj = signal<Record<string, string | null>>({ margin: '10px', marginLeft: '2px' });
    const { container } = env.mount(() => <div style={obj.get()} />);
    const el = container.firstElementChild as HTMLDivElement;
    expect([el.style.marginTop, el.style.marginLeft]).toEqual(['10px', '2px']);

    obj.set({ margin: '20px', marginLeft: null });
    flush();
    expect([el.style.marginTop, el.style.marginRight, el.style.marginLeft]).toEqual(['20px', '20px', '']);

    // b. Normal reactive style object: omitting longhand leaves it cleared after shorthand update.
    const omitObj = signal<Record<string, string>>({ margin: '10px', marginLeft: '2px' });
    const { container: omitContainer } = env.mount(() => <div style={omitObj.get()} />);
    const omitEl = omitContainer.firstElementChild as HTMLDivElement;
    expect([omitEl.style.marginTop, omitEl.style.marginLeft]).toEqual(['10px', '2px']);

    omitObj.set({ margin: '20px' });
    flush();
    expect([omitEl.style.marginTop, omitEl.style.marginRight, omitEl.style.marginLeft]).toEqual(['20px', '20px', '']);

    // c1. Clearing !important longhand while updating normal shorthand applies the new shorthand cleanly.
    const normal1 = signal<Record<string, string>>({ margin: '10px' });
    const imp1 = signal<Record<string, string | null>>({});
    const impEl1 = document.createElement('div');
    env.root(() => bindStyle(impEl1, '', () => normal1.get(), () => imp1.get()));
    imp1.set({ 'margin-left': '2px' });
    flush();
    expect([impEl1.style.getPropertyValue('margin-top'), impEl1.style.getPropertyValue('margin-left'), impEl1.style.getPropertyPriority('margin-left')]).toEqual(['10px', '2px', 'important']);

    normal1.set({ margin: '20px' });
    imp1.set({ 'margin-left': null });
    flush();
    expect([impEl1.style.getPropertyValue('margin-top'), impEl1.style.getPropertyValue('margin-left'), impEl1.style.getPropertyPriority('margin-left')]).toEqual(['20px', '20px', '']);

    // c2. Clearing !important shorthand while setting a normal longhand retains the new longhand.
    const normal2 = signal<Record<string, string>>({});
    const imp2 = signal<Record<string, string | null>>({ margin: '10px' });
    const impEl2 = document.createElement('div');
    env.root(() => bindStyle(impEl2, '', () => normal2.get(), () => imp2.get()));
    expect([impEl2.style.getPropertyValue('margin-top'), impEl2.style.getPropertyPriority('margin-top'), impEl2.style.getPropertyValue('margin-left')]).toEqual(['10px', 'important', '10px']);

    normal2.set({ 'margin-left': '8px' });
    imp2.set({ margin: null });
    flush();
    expect([impEl2.style.getPropertyValue('margin-top'), impEl2.style.getPropertyValue('margin-left'), impEl2.style.getPropertyPriority('margin-left')]).toEqual(['', '8px', '']);
  });

  it('handles reactive spreads: attributes, classes, listeners, camelCase events, nullish props, xlink, and cleanup', () => {
    const extra = signal<Record<string, unknown>>({ title: 'a', 'data-x': 1 });
    const click = vi.fn();
    const r1 = env.mount(() => <button class="base" {...extra.get()} onclick={click} />);
    const b = r1.container.querySelector('button')!;
    expect([b.title, b.getAttribute('data-x'), b.className]).toEqual(['a', '1', 'base']);
    extra.set({ class: 'other', 'aria-label': 'L' });
    flush();
    expect([b.hasAttribute('title'), b.getAttribute('aria-label')]).toEqual([false, 'L']);
    b.click();
    expect(click).toHaveBeenCalledOnce();

    // Non-delegated listener outlives other key updates, swaps handler, goes with key & unmount.
    const h = vi.fn(), h2 = vi.fn();
    const fp = signal<Record<string, unknown>>({ onfocus: h, title: 'one' });
    const r2 = env.mount(() => <input {...fp.get()} />);
    const input = r2.container.querySelector('input')!;
    const focus = () => input.dispatchEvent(new FocusEvent('focus'));
    focus();
    fp.set({ onfocus: h, title: 'two' }); flush(); expect(input.title).toBe('two'); focus(); expect(h).toHaveBeenCalledTimes(2);
    fp.set({ onfocus: h2, title: 'two' }); flush(); focus(); expect([h.mock.calls.length, h2.mock.calls.length]).toEqual([2, 1]);
    fp.set({ title: 'three' }); flush(); focus(); expect(h2).toHaveBeenCalledTimes(1);
    fp.set({ onfocus: h, title: 'three' }); flush(); focus(); expect(h).toHaveBeenCalledTimes(3);
    r2.unmount();
    focus();
    expect([h.mock.calls.length, h2.mock.calls.length]).toEqual([3, 1]);

    // pointercapture events are not capture-phase.
    const got = vi.fn(), lost = vi.fn();
    const r3 = env.mount(() => <div {...{ ongotpointercapture: got, onlostpointercapture: lost }} />);
    r3.container.querySelector('div')!.dispatchEvent(new Event('gotpointercapture'));
    r3.container.querySelector('div')!.dispatchEvent(new Event('lostpointercapture'));
    expect([got.mock.calls.length, lost.mock.calls.length]).toEqual([1, 1]);

    // Spread class removal preserves scope & directives; bare element removes class attribute.
    const cp = signal<Record<string, unknown>>({ class: 'old', title: 't' });
    const active = signal(true);
    const el = document.createElement('div');
    env.root(() => spread(el, () => cp.get(), 'fw-scope', () => ({ active: active.get() })));
    expect(el.className).toBe('old fw-scope active');
    cp.set({ title: 't' }); flush(); expect(el.className).toBe('fw-scope active');
    cp.set({ class: 'new' }); flush(); expect(el.className).toBe('new fw-scope active');
    cp.set({}); active.set(false); flush(); expect(el.className).toBe('fw-scope');
    const bare = document.createElement('div');
    const p2 = signal<Record<string, unknown>>({ class: 'old' });
    env.root(() => spread(bare, () => p2.get()));
    p2.set({}); flush(); expect(bare.hasAttribute('class')).toBe(false);

    // Nullish props with style: directives do not throw.
    const np = signal<Record<string, unknown> | null | undefined>(null);
    const styleEl = document.createElement('div');
    env.root(() => spread(styleEl, () => np.get() as Record<string, unknown>, undefined, undefined, () => ({ color: 'red' })));
    flush();
    expect(styleEl.style.color).toBe('red');
    np.set(undefined); flush(); expect(styleEl.style.color).toBe('red');
    np.set({ style: 'display: flex' }); flush(); expect([styleEl.style.display, styleEl.style.color]).toEqual(['flex', 'red']);

    // CamelCase DOM event normalization & custom event casing preservation.
    const clicks: string[] = [], scrolls: number[] = [], custom: string[] = [];
    const evProps = signal<Record<string, unknown>>({ onclick: () => clicks.push('lower'), onScroll: () => scrolls.push(1), onValueChanged: () => custom.push('changed') });
    const r4 = env.mount(() => <button {...evProps.get()}>go</button>);
    const evBtn = r4.container.querySelector('button')!;
    const fireAll = () => {
      evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
      evBtn.dispatchEvent(new Event('scroll'));
      evBtn.dispatchEvent(new CustomEvent('ValueChanged'));
    };
    fireAll();
    expect([clicks, scrolls, custom]).toEqual([['lower'], [1], ['changed']]);
    evProps.set({ onClick: () => clicks.push('camel') }); flush(); fireAll();
    expect([clicks, scrolls, custom]).toEqual([['lower', 'camel'], [1], ['changed']]);
    const local = () => clicks.push('local');
    evProps.set({ onclick: local, onClick: () => clicks.push('ext') }); flush();
    evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    evProps.set({ onclick: local }); flush();
    evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(clicks).toEqual(['lower', 'camel', 'ext', 'local']);
    r4.unmount();
    evBtn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(clicks).toEqual(['lower', 'camel', 'ext', 'local']);

    // Namespaced SVG xlink:* removal in setAttribute and spread.
    const XLINK_NS = 'http://www.w3.org/1999/xlink';
    const useEl = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    setAttribute(useEl, 'xlink:href', '#icon-a');
    expect(useEl.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-a');
    setAttribute(useEl, 'xlink:href', null);
    expect(useEl.hasAttributeNS(XLINK_NS, 'href')).toBe(false);
    const xp = signal<Record<string, unknown>>({ 'xlink:href': '#icon-b' });
    const useEl2 = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    env.root(() => spread(useEl2, () => xp.get()));
    expect(useEl2.getAttributeNS(XLINK_NS, 'href')).toBe('#icon-b');
    xp.set({}); flush(); expect(useEl2.hasAttributeNS(XLINK_NS, 'href')).toBe(false);

    // Delegated handler cleanup on dispose without clobbering another writer, and literal "on" attribute.
    const delEl = document.createElement('button') as HTMLButtonElement & { $$click?: unknown };
    const h1 = vi.fn(), hOther = vi.fn();
    const stop1 = env.root(() => spread(delEl, () => ({ onclick: h1, on: 'yes' })));
    expect(delEl.$$click).toBe(h1);
    expect(delEl.getAttribute('on')).toBe('yes');
    stop1();
    expect(delEl.$$click).toBeUndefined();
    const stop2 = env.root(() => spread(delEl, () => ({ onclick: h1 })));
    delEl.$$click = hOther;
    stop2();
    expect(delEl.$$click).toBe(hOther);
  });

  it('preserves typed <option value={1}> in direct and spread forms and clears typed value when removed', () => {
    const one = signal<number>(1);
    const many = signal<number[]>([1]);
    const extra = { title: 'opt' };
    const r1 = env.mount(() => (
      <div>
        <select bind:value={one}><option value={0}>zero</option><option value={1}>one</option></select>
        <select value={1}><option value={0}>zero</option><option value={1}>one</option></select>
        <select bind:value={one}><option {...extra} value={0}>zero</option><option {...extra} value={1}>one</option></select>
        <select multiple bind:value={many}><option {...extra} value={0}>zero</option><option {...extra} value={1}>one</option></select>
      </div>
    ));
    flush();
    const [bound, oneWay, spSingle, spMulti] = r1.container.querySelectorAll('select');
    expect([bound!.selectedIndex, oneWay!.selectedIndex, spSingle!.selectedIndex]).toEqual([1, 1, 1]);
    expect([...spMulti!.options].map((o) => o.selected)).toEqual([false, true]);
    bound!.selectedIndex = 0;
    bound!.dispatchEvent(new Event('change'));
    expect(one.get()).toBe(0);

    const p = signal<Record<string, unknown>>({ value: 1 });
    const r2 = env.mount(() => <select><option {...p.get()}>one</option></select>);
    const opt = r2.container.querySelector('option')! as HTMLOptionElement & { __value?: unknown };
    expect([opt.__value, opt.value]).toEqual([1, '1']);
    p.set({});
    flush();
    expect([opt.__value, opt.value]).toEqual([undefined, '']);
  });
});

describe('events, svg & components', () => {
  it('handles delegated, non-delegated, capture, and reactive handler props', () => {
    const log: string[] = [];
    const scroll = vi.fn(), capture = vi.fn(), late = vi.fn();
    const h = signal<() => void>(() => {});
    const Btn = (p: { onclick: () => void }) => <button class="late" onclick={p.onclick} />;
    const { container, unmount } = env.mount(() => (
      <div onscroll={scroll} onclickcapture={capture} onclick={(e) => log.push(`div ${(e.currentTarget as Element).tagName}`)}>
        <button class="inner" onclick={(e) => log.push(`button ${(e.currentTarget as Element).tagName}`)}><span>x</span></button>
        <a onclick={(e) => { log.push('a'); e.stopPropagation(); }}>y</a>
        <Btn onclick={h.get()} />
      </div>
    ));
    container.querySelector('span')!.click();
    container.querySelector('a')!.click();
    expect(log).toEqual(['button BUTTON', 'div DIV', 'a']);
    expect(capture).toHaveBeenCalledTimes(2);
    const div = container.firstElementChild!;
    div.dispatchEvent(new Event('scroll'));
    expect(scroll).toHaveBeenCalledOnce();
    h.set(() => late);
    flush();
    container.querySelector<HTMLButtonElement>('.late')!.click();
    expect(late).toHaveBeenCalledOnce();
    unmount();
    div.dispatchEvent(new Event('scroll'));
    expect(scroll).toHaveBeenCalledOnce();
  });

  it('creates SVG elements in SVG namespace and handles components, props, bind:, Dynamic, memoized props, and disposal', () => {
    const show = signal(true);
    const Part = () => <circle r="2" />;
    const NS = 'http://www.w3.org/2000/svg';
    const rSvg = env.mount(() => (
      <svg width={10} viewBox="0 0 10 10">
        {show.get() ? <path d="M0 0" class="l" /> : <line x1="1" />}
        <Part />
      </svg>
    ));
    const svg = rSvg.container.querySelector('svg')!;
    expect([svg.namespaceURI, svg.querySelector('path')!.namespaceURI, svg.querySelector('path')!.getAttribute('class'), svg.querySelector('circle')!.namespaceURI]).toEqual([NS, NS, 'l', NS]);
    show.set(false);
    flush();
    expect(svg.querySelector('line')!.namespaceURI).toBe(NS);

    // Live getters, snippet children, mergeProps/splitProps, bind:, Dynamic, memoized prop, and disposal.
    const label = signal('a');
    const Box = (p: { label: string; children?: JSX.Element }) => <div><b>{p.label}</b>{p.children}</div>;
    const rBox = env.mount(() => <Box label={label.get()}><i>kid</i></Box>);
    expect(html(rBox.container)).toBe('<div><b>a</b><i>kid</i></div>');
    const kid = rBox.container.querySelector('i');
    label.set('b');
    flush();
    expect(html(rBox.container)).toBe('<div><b>b</b><i>kid</i></div>');
    expect(rBox.container.querySelector('i')).toBe(kid);

    const v = signal(1);
    const [mine, rest] = splitProps(mergeProps({ get a() { return v.get(); }, b: 2 }, { c: 3 }), ['a']);
    expect(mine.a).toBe(1);
    expect(Object.keys(rest).sort()).toEqual(['b', 'c']);
    v.set(5);
    expect(mine.a).toBe(5);

    const open = signal(false);
    const Toggle = (p: { open: boolean }) => <button onclick={() => (p.open = !p.open)}>{String(p.open)}</button>;
    const rToggle = env.mount(() => <Toggle bind:open={open} />);
    rToggle.container.querySelector('button')!.click();
    flush();
    expect([open.get(), rToggle.container.textContent]).toEqual([true, 'true']);

    const tag = signal<string>('h2');
    const rDyn = env.mount(() => <Dynamic component={tag.get()} class="t" id="x">hi</Dynamic>);
    expect(rDyn.container.querySelector('h2#x.t')!.textContent).toBe('hi');
    tag.set('h3');
    flush();
    expect(rDyn.container.querySelector('h3#x.t')).not.toBeNull();

    const phase = signal<'idle' | 'busy' | 'error'>('idle');
    const runs: (string | null)[] = [];
    const MemoChild = (props: { src: string | null }) => (effect(() => void runs.push(props.src)), null);
    env.mount(() => <MemoChild src={phase.get() === 'error' ? null : 'a.png'} />);
    flush();
    phase.set('busy'); flush();
    phase.set('error'); flush();
    expect(runs).toEqual(['a.png', null]);

    const cleanup = vi.fn();
    const s: Signal<number> = signal(0);
    const Disp = () => (onCleanup(cleanup), <i>{s.get()}</i>);
    env.mount(() => <Disp />).unmount();
    expect(cleanup).toHaveBeenCalledOnce();
    expect((s as unknown as { _targets: unknown })._targets).toBeUndefined();
  });
});

describe('text runs', () => {
  it('renders runs as one text node, splits on non-text parts, preserves shared deps, snippets, and fragment runs', () => {
    const a = signal(1), b = signal(60);
    const r1 = env.mount(() => <p>Epoch {a.get()}/{b.get()}</p>);
    const p = r1.container.querySelector('p')!;
    expect([p.childNodes.length, p.textContent]).toEqual([1, 'Epoch 1/60']);
    const first = p.firstChild;
    a.set(2);
    flush();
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
    withIcon.set(true); flush();
    expect(btn.querySelector('svg')).not.toBeNull();
    const before = made;
    label.set('M'); flush();
    expect([btn.textContent, made]).toEqual(['M', before]);
    expect(btn.firstChild).toBe(btn.querySelector('svg'));

    const Box = (props: { children?: JSX.Element }) => <span>Save {props.children}</span>;
    const r4 = env.mount(() => <Box><b>now</b></Box>);
    expect(html(r4.container.querySelector('span')!)).toBe('Save <b>now</b>');

    const fn = signal(1);
    const Frag = () => <>Count {fn.get()}</>;
    const r5 = env.mount(() => <div><Frag /></div>);
    const fdiv = r5.container.querySelector('div')!;
    expect(fdiv.textContent).toBe('Count 1');
    expect([...fdiv.childNodes].filter((x) => x.nodeType === 3 && (x as Text).data)).toHaveLength(1);
    fn.set(2); flush();
    expect(fdiv.textContent).toBe('Count 2');

    // Shared signal dependency across a text run split on a later expression.
    const active = signal(true);
    const badge = () => {
      const strong = document.createElement('strong');
      strong.textContent = 'live';
      return strong;
    };
    const r6 = env.mount(() => {
      const host = document.createElement('p');
      const text = host.appendChild(document.createTextNode(''));
      run(text, [() => (active.get() ? 'on' : 'off'), ': ', () => (active.get() ? badge() : 'idle')]);
      return host;
    });
    flush();
    expect([r6.container.textContent, r6.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
    active.set(false); flush();
    expect([r6.container.textContent, r6.container.querySelector('strong')]).toEqual(['off: idle', null]);
    active.set(true); flush();
    expect([r6.container.textContent, r6.container.querySelector('strong')?.textContent]).toEqual(['on: live', 'live']);
  });
});
