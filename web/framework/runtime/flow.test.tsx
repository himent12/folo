// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { createRoot, Dynamic, For, Index, Key, Match, Portal, Show, Switch, deep, effect, flush, onCleanup, signal } from 'fw';
import { transition } from 'fw/internal';
import { expectSameNodes, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const text = (el: Element) => el.textContent;

describe('Show, Switch, Key, Dynamic & conditionals', () => {
  it('Show creates on truthy, disposes on falsy, keeps content while truthy, and re-creates when keyed', () => {
    const v = signal<number | null>(1);
    const created = vi.fn(), disposed = vi.fn();
    const Inner = (p: { v: () => number }) => (created(), onCleanup(disposed), <b>{p.v()}</b>);
    const r1 = env.mount(() => <div><Show when={v.get()} fallback={<i>none</i>}>{(n) => <Inner v={n} />}</Show></div>);
    expect(text(r1.container)).toBe('1');
    const b = r1.container.querySelector('b');
    v.set(2); flush();
    expect([text(r1.container), created.mock.calls.length]).toEqual(['2', 1]);
    expect(r1.container.querySelector('b')).toBe(b);
    v.set(null); flush();
    expect([text(r1.container), disposed.mock.calls.length]).toEqual(['none', 1]);

    const kv = signal('a');
    const r2 = env.mount(() => <Show when={kv.get()} keyed>{(x) => <b>{x()}</b>}</Show>);
    const kb = r2.container.querySelector('b');
    kv.set('b'); flush();
    expect(text(r2.container)).toBe('b');
    expect(r2.container.querySelector('b')).not.toBe(kb);

    // Nested Show inside For: inner effects die with their row.
    const rows = signal([1, 2, 3]), flag = signal(true);
    const runs: number[] = [];
    const r3 = env.mount(() => (
      <ul>
        <For each={rows.get()}>
          {(r) => (
            <li>
              <Show when={flag.get()}>{() => (effect(() => void runs.push(r() * (flag.get() ? 1 : -1))), <span>{r()}</span>)}</Show>
            </li>
          )}
        </For>
      </ul>
    ));
    flush(); expect(runs).toEqual([1, 2, 3]);
    rows.set([1, 3]); flush();
    flag.set(false); flush();
    expect(runs).toEqual([1, 2, 3]);
    expect(r3.container.querySelectorAll('span')).toHaveLength(0);
  });

  it('Switch, Key, JSX conditionals/&&, and Dynamic ref forwarding behave cleanly', () => {
    const n = signal(1);
    const made = vi.fn();
    const Big = () => (made(), <b>big</b>);
    const r1 = env.mount(() => <div>{n.get() > 5 ? <Big /> : n.get() > 2 ? 'mid' : <i>{n.get()}</i>}</div>);
    expect(text(r1.container)).toBe('1');
    n.set(2); flush(); expect(text(r1.container)).toBe('2');
    n.set(3); flush(); expect(text(r1.container)).toBe('mid');
    n.set(6); flush(); n.set(7); flush();
    expect(made).toHaveBeenCalledTimes(1);

    // Branch in a fragment next to changing text is not re-created; nested conditional/&& preserves inner DOM & never renders "0".
    const t = signal('a'), fMade = vi.fn();
    const C = () => (fMade(), <b />);
    const Frag = () => <>{t.get()}{t.get() !== 'zzz' && <C />}</>;
    env.mount(() => <div><Frag /></div>);
    t.set('b'); flush(); t.set('c'); flush();
    expect(fMade).toHaveBeenCalledTimes(1);

    const outer = signal(true), count = signal(1), staticZero = 0;
    let childMounts = 0;
    const Child = () => (childMounts++, <span class="child">ok</span>);
    const r2 = env.mount(() => (
      <div>
        <section class="nested-ternary">{outer.get() && (count.get() ? <Child /> : <em class="alt">no</em>)}</section>
        <section class="nested-and">{outer.get() ? count.get() && <b class="kept">yes</b> : <i class="off">off</i>}</section>
        <section class="static-zero">{staticZero && <u class="never">nope</u>}</section>
      </div>
    ));
    flush();
    const firstChild = r2.container.querySelector('.child');
    const firstKept = r2.container.querySelector('.kept');
    expect(firstChild).not.toBeNull();
    expect(firstKept).not.toBeNull();
    expect([childMounts, r2.container.querySelector('.static-zero')?.textContent]).toEqual([1, '']);
    count.set(2); flush();
    expect(r2.container.querySelector('.child')).toBe(firstChild);
    expect(r2.container.querySelector('.kept')).toBe(firstKept);
    expect(childMounts).toBe(1);
    count.set(0); flush();
    expect([r2.container.querySelector('.nested-ternary')?.textContent, r2.container.querySelector('.nested-and')?.textContent]).toEqual(['no', '']);

    // Switch & Key.
    const sw = signal(1);
    const r3 = env.mount(() => (
      <Switch fallback={<i>other</i>}>
        <Match when={sw.get() === 1}>one</Match>
        <Match when={sw.get() === 2}>two</Match>
      </Switch>
    ));
    expect(text(r3.container)).toBe('one');
    sw.set(2); flush(); expect(text(r3.container)).toBe('two');
    sw.set(3); flush(); expect(text(r3.container)).toBe('other');

    const k = signal('a'), other = signal(0), kMade = vi.fn();
    const KC = () => (kMade(), <b>{other.get()}</b>);
    const keyArgCounts: number[] = [];
    env.mount(() => (
      <Key when={k.get()}>
        {function () {
          keyArgCounts.push(arguments.length);
          return <KC />;
        }}
      </Key>
    ));
    other.set(1); flush(); expect(kMade).toHaveBeenCalledTimes(1);
    k.set('b'); flush(); expect(kMade).toHaveBeenCalledTimes(2);
    expect(keyArgCounts).toEqual([0, 0]);

    // Dynamic direct ref (signal + callback) across tag swaps and unmount.
    const tag = signal<'button' | 'a'>('button');
    const elRef = signal<Element | undefined>(undefined);
    const cbSeen: string[] = [];
    const r4 = env.mount(() => <Dynamic component={tag.get()} ref={elRef}>go</Dynamic>);
    flush(); expect(elRef.peek()?.tagName).toBe('BUTTON');
    tag.set('a'); flush(); expect(elRef.peek()?.tagName).toBe('A');
    r4.unmount(); expect(elRef.peek()).toBeUndefined();
    env.mount(() => <Dynamic component="span" ref={(el: Element) => cbSeen.push(el.tagName)}>hi</Dynamic>);
    flush(); expect(cbSeen).toEqual(['SPAN']);
  });

  it('updates direct reactive fallbacks in Show, Switch, For, and Index and recovers if fallback throws', () => {
    const ok = signal(false), mode = signal<'a' | 'none'>('none'), msg = signal('loading'), alt = signal(false);
    let showFbDisposed = 0, switchFbDisposed = 0;
    const ShowFb = (p: { label: string }) => (onCleanup(() => showFbDisposed++), <span class="show-fb">{p.label}</span>);
    const SwitchFb = (p: { label: string }) => (onCleanup(() => switchFbDisposed++), <span class="switch-fb">{p.label}</span>);
    const items = signal<string[]>([]), emptyText = signal('nothing yet');

    const { container } = env.mount(() => (
      <div>
        <section class="show-prim"><Show when={ok.get()} fallback={msg.get()}>{() => <span class="show-main">main</span>}</Show></section>
        <section class="show-cond"><Show when={ok.get()} fallback={alt.get() ? <ShowFb label="second" /> : <em class="show-first">first</em>}>{() => <span>main2</span>}</Show></section>
        <section class="switch-prim"><Switch fallback={msg.get()}><Match when={mode.get() === 'a'}>{() => <span class="switch-a">A</span>}</Match></Switch></section>
        <section class="switch-cond"><Switch fallback={alt.get() ? <SwitchFb label="s2" /> : <em class="switch-first">s1</em>}><Match when={mode.get() === 'a'}>{() => <span>A2</span>}</Match></Switch></section>
        <section class="for-box"><For each={items.get()} key={(x) => x} fallback={emptyText.get()}>{(x) => <span class="for-item">{x()}</span>}</For></section>
        <section class="idx-box"><Index each={items.get()} fallback={emptyText.get()}>{(x) => <span class="idx-item">{x()}</span>}</Index></section>
      </div>
    ));
    flush();
    const q = (s: string) => container.querySelector(s)?.textContent;
    expect([q('.show-prim'), q('.switch-prim'), q('.show-first'), q('.switch-first'), q('.for-box'), q('.idx-box')]).toEqual([
      'loading', 'loading', 'first', 's1', 'nothing yet', 'nothing yet',
    ]);

    msg.set('still loading'); alt.set(true); emptyText.set('filtered to 0'); flush();
    expect([q('.show-prim'), q('.switch-prim'), q('.show-fb'), q('.switch-fb'), q('.for-box'), q('.idx-box')]).toEqual([
      'still loading', 'still loading', 'second', 's2', 'filtered to 0', 'filtered to 0',
    ]);

    ok.set(true); mode.set('a'); items.set([]); flush();
    expect([q('.show-main'), q('.switch-a'), q('.for-box')]).toEqual(['main', 'A', 'filtered to 0']);
    expect(showFbDisposed).toBeGreaterThanOrEqual(1);
    expect(switchFbDisposed).toBeGreaterThanOrEqual(1);

    items.set(['one']); flush(); expect(container.querySelectorAll('.for-item')).toHaveLength(1);
    emptyText.set('back to empty'); items.set([]); flush();
    expect([q('.for-box'), q('.idx-box')]).toEqual(['back to empty', 'back to empty']);

    // Throwing fallback recovers once list updates after error clears.
    const errList = signal<string[]>([]), boom = signal(true);
    env.root(() => {
      const listMemo = For({
        get each() { return errList.get(); },
        key: (x) => x,
        get fallback() {
          if (boom.get()) throw new Error('fallback boom');
          return document.createTextNode('recovered');
        },
        children: (x) => document.createTextNode(x()),
      }) as unknown as () => Array<() => Node>;
      expect(() => listMemo()).toThrow('fallback boom');
      boom.set(false);
      errList.set(['x']);
      expect(listMemo()).toHaveLength(1);
      errList.set([]);
      const nodes = listMemo();
      expect(nodes).toHaveLength(1);
      expect(nodes[0]!().textContent).toBe('recovered');
    });
  });

  it('Show clears prior branch transitions before throwing so recovery does not double-run outros', () => {
    const mode = signal<'a' | 'throw' | 'b'>('a');
    let leaveCalls = 0;
    const outFn = () => (leaveCalls++, { duration: 0 });
    const { container } = env.mount(() => (
      <div>
        <Show when={mode.get()} keyed>
          {(v) => {
            if (v() === 'throw') throw new Error('branch-boom');
            if (v() === 'b') return <em>b</em>;
            const el = <b>a</b> as unknown as HTMLElement;
            transition(el, outFn, undefined, 2);
            return el;
          }}
        </Show>
      </div>
    ));
    flush();
    const bEl = container.querySelector('b') as HTMLElement & { $$leave?: unknown };
    let leaveWrites = 0, leaveVal: unknown;
    Object.defineProperty(bEl, '$$leave', {
      configurable: true,
      get: () => leaveVal,
      set: (fn) => { if (typeof fn === 'function') leaveWrites++; leaveVal = fn; },
    });
    mode.set('throw');
    expect(() => flush()).toThrow('branch-boom');
    expect([leaveWrites, leaveCalls]).toEqual([1, 0]);
    mode.set('b'); flush();
    expect([leaveWrites, leaveCalls, text(container)]).toEqual([1, 1, 'b']);
  });
});

describe('For', () => {
  const mk = (id: number, label = `L${id}`) => ({ id, label });
  const setup = (initial: { id: number; label: string }[]) => {
    const list = signal(initial);
    const r = env.mount(() => (
      <ul>
        <For each={list.get()} key={(x) => x.id} fallback={<li>empty</li>}>
          {(item, i) => <li>{i()}:{item().label}</li>}
        </For>
      </ul>
    ));
    return { list, ...r, ul: r.container.querySelector('ul')!, lis: () => [...r.container.querySelectorAll('li')] };
  };

  it('keeps DOM nodes by key, updates items/indices, minimizes moves, and passes random reorders', () => {
    const items = [1, 2, 3, 4, 5].map((id) => mk(id));
    const { list, lis, container } = setup(items);
    const before = lis();
    list.set([items[4]!, items[1]!, items[2]!, items[3]!, items[0]!]); flush();
    expectSameNodes(lis(), [before[4]!, before[1]!, before[2]!, before[3]!, before[0]!]);
    expect(text(container)).toBe('0:L51:L22:L33:L44:L1');

    list.set([{ id: 5, label: 'five' }, ...list.peek().slice(1)]); flush();
    expect(lis()[0]).toBe(before[4]);
    expect(lis()[0]!.textContent).toBe('0:five');
    list.set([]); flush(); expect(text(container)).toBe('empty');
    list.set(items.slice(0, 2)); flush(); expect(text(container)).toBe('0:L11:L2');

    // Swap = 2 DOM moves.
    const items20 = Array.from({ length: 20 }, (_, i) => mk(i, String(i)));
    const s20 = setup(items20);
    const spy = env.spyOn(s20.ul, 'insertBefore');
    const next = items20.slice();
    [next[1], next[18]] = [next[18]!, next[1]!];
    s20.list.set(next); flush();
    expect(spy).toHaveBeenCalledTimes(2);
    expect(text(s20.container)).toBe(next.map((x, i) => `${i}:${x.label}`).join(''));

    // Random reorders converge to exact order.
    const items30 = Array.from({ length: 30 }, (_, i) => mk(i, String(i)));
    const s30 = setup(items30);
    let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    for (let round = 0; round < 20; round++) {
      const n = items30.filter(() => rand() > 0.3).sort(() => rand() - 0.5);
      s30.list.set(n); flush();
      expect(s30.lis().map((li) => li.textContent)).toEqual(n.map((x, i) => `${i}:${x.label}`));
    }
  });

  it('fast-paths append, prepend, middle insert/remove, same-order update, adjacent swap, rotate, replace, and disjoint full replace', () => {
    const s = setup([mk(2), mk(3)]);
    const orig = s.lis();
    s.list.set([mk(2), mk(3), mk(5), mk(6)]); flush();
    expectSameNodes(s.lis().slice(0, 2), orig);
    expect(text(s.container)).toBe('0:L21:L32:L53:L6');

    const beforePrepend = s.lis();
    s.list.set([mk(0), mk(1), mk(2), mk(3), mk(5), mk(6)]); flush();
    expectSameNodes(s.lis().slice(2), beforePrepend);

    const beforeMid = s.lis();
    s.list.set([mk(0), mk(1), mk(2), mk(3), mk(4), mk(5), mk(6)]); flush();
    expectSameNodes(s.lis().slice(0, 4), beforeMid.slice(0, 4));
    expectSameNodes(s.lis().slice(5), beforeMid.slice(4));

    const beforeRemove = s.lis();
    s.list.set([mk(0), mk(1), mk(5), mk(6)]); flush();
    expectSameNodes(s.lis(), [beforeRemove[0]!, beforeRemove[1]!, beforeRemove[5]!, beforeRemove[6]!]);
    s.list.set([mk(5)]); flush();
    expectSameNodes(s.lis(), [beforeRemove[5]!]);

    // Same-key same-order update skips DOM ops completely.
    const items100 = Array.from({ length: 100 }, (_, i) => mk(i, `r${i}`));
    const s100 = setup(items100);
    const before100 = s100.lis();
    const ins = env.spyOn(s100.ul, 'insertBefore');
    const rep = env.spyOn(s100.ul, 'replaceChild');
    const rem = env.spyOn(s100.ul, 'removeChild');
    s100.list.set(items100.map((x, i) => (i % 10 === 0 ? mk(x.id, `u${i}`) : x))); flush();
    expect([ins.mock.calls.length, rep.mock.calls.length, rem.mock.calls.length]).toEqual([0, 0, 0]);
    expectSameNodes(s100.lis(), before100);
    expect([s100.lis()[0]!.textContent, s100.lis()[10]!.textContent, s100.lis()[1]!.textContent]).toEqual(['0:u0', '10:u10', '1:r1']);

    // Adjacent swap (1 move), rotate right (1 move), rotate left (1 move), single-row replace (replaceChild), disjoint full replace.
    const sf = setup([mk(1), mk(2), mk(3), mk(4), mk(5)]);
    const fIns = env.spyOn(sf.ul, 'insertBefore');
    const fRep = env.spyOn(sf.ul, 'replaceChild');

    const bSwap = sf.lis();
    sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1);
    expectSameNodes(sf.lis(), [bSwap[0]!, bSwap[2]!, bSwap[1]!, bSwap[3]!, bSwap[4]!]);

    fIns.mockClear();
    const bRotR = sf.lis();
    sf.list.set([mk(1), mk(4), mk(3), mk(2), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1);
    expectSameNodes(sf.lis(), [bRotR[0]!, bRotR[3]!, bRotR[1]!, bRotR[2]!, bRotR[4]!]);

    fIns.mockClear();
    const bRotL = sf.lis();
    sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1);
    expectSameNodes(sf.lis(), [bRotL[0]!, bRotL[2]!, bRotL[3]!, bRotL[1]!, bRotL[4]!]);

    fRep.mockClear();
    const bRep = sf.lis();
    sf.list.set([mk(1), mk(3), mk(99), mk(4), mk(5)]); flush();
    expect(fRep).toHaveBeenCalledTimes(1);
    expect(sf.lis()[0]).toBe(bRep[0]);
    expect(sf.lis()[2]).not.toBe(bRep[2]);
    expect(sf.lis()[2]!.textContent).toBe('2:L99');

    const bFull = sf.lis();
    sf.list.set([mk(10), mk(11), mk(12)]); flush();
    const aFull = sf.lis();
    expect(aFull).toHaveLength(3);
    for (const node of aFull) expect(bFull).not.toContain(node);
    expect(text(sf.container)).toBe('0:L101:L112:L12');
  });

  it('preserves focus across moves, hoists focus check when outside, and follows focus listener redirection', () => {
    const list1 = signal([1, 2, 3]);
    const r1 = env.mount(() => <div><For each={list1.get()}>{(n) => <button>{n()}</button>}</For></div>);
    const third = r1.container.querySelectorAll('button')[2]!;
    third.focus();
    list1.set([3, 1, 2]); flush();
    expect(r1.container.querySelectorAll('button')[0]).toBe(third);
    expect(document.activeElement).toBe(third);

    const list2 = signal([1, 2, 3, 4, 5]);
    const r2 = env.mount(() => (
      <section>
        <button id="outside">outside</button>
        <ul><For each={list2.get()}>{(n) => <li><input value={String(n())} /></li>}</For></ul>
      </section>
    ));
    const outside = r2.container.querySelector<HTMLButtonElement>('#outside')!;
    const ul = r2.container.querySelector('ul')!;
    const rowSpies = [...ul.querySelectorAll('li')].map((li) => env.spyOn(li, 'contains'));
    const parentSpy = env.spyOn(ul, 'contains');

    outside.focus();
    list2.set([5, 3, 1, 4, 2]); flush();
    expect(parentSpy).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(outside);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();

    parentSpy.mockClear();
    list2.set([2, 3, 1, 4, 5]); flush();
    expect(parentSpy).toHaveBeenCalledTimes(1);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();

    parentSpy.mockClear();
    outside.blur();
    list2.set([5, 3, 1, 4, 2]); flush();
    expect(parentSpy).not.toHaveBeenCalled();

    ul.tabIndex = -1; ul.focus(); parentSpy.mockClear();
    list2.set([2, 3, 1, 4, 5]); flush();
    expect(parentSpy).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(ul);

    parentSpy.mockClear(); outside.focus();
    list2.set([2, 3, 1, 4, 5, 6]); flush();
    list2.set([2, 3, 1, 4, 5]); flush();
    expect(parentSpy).not.toHaveBeenCalled();

    const targetInput = ul.querySelectorAll('input')[0]!;
    targetInput.focus();
    list2.set([5, 3, 1, 4, 2]); flush(); expect(document.activeElement).toBe(targetInput);
    list2.set([4, 2, 5, 1, 3]); flush(); expect(document.activeElement).toBe(targetInput);

    const doomed = ul.querySelectorAll('input')[0]!;
    doomed.focus();
    list2.set([3, 1, 5, 2]); flush();
    expect(document.activeElement).not.toBe(doomed);

    // Focus listener redirecting focus from B to A during swap.
    const list3 = signal(['A', 'M', 'B']);
    const r3 = env.mount(() => <ul><For each={list3.get()}>{(id) => <li><input data-id={id()} /></li>}</For></ul>);
    const inputA = r3.container.querySelector<HTMLInputElement>('input[data-id="A"]')!;
    const inputB = r3.container.querySelector<HTMLInputElement>('input[data-id="B"]')!;
    inputB.focus();
    inputB.addEventListener('focus', () => inputA.focus());
    list3.set(['B', 'M', 'A']); flush();
    expect(document.activeElement).toBe(inputA);
  });

  it('preserves FIFO identity on duplicate keys across reorders, suffix trims, inserts, swaps, and rotations', () => {
    // 1. General duplicate reorders past shared prefix.
    const list = signal(['a', 'b', 'a']);
    const r1 = env.mount(() => <p><For each={list.get()}>{(x) => <i>{x()}</i>}</For></p>);
    expect(text(r1.container)).toBe('aba');
    list.set(['a', 'a', 'b', 'a']); flush(); expect(text(r1.container)).toBe('aaba');
    list.set(['a', 'x', 'a', 'b', 'y', 'a']); flush();
    const b1 = [...r1.container.querySelectorAll('i')];
    list.set(['a', 'b', 'a', 'x', 'a', 'y']); flush();
    expectSameNodes([...r1.container.querySelectorAll('i')], [b1[0]!, b1[3]!, b1[2]!, b1[1]!, b1[5]!, b1[4]!]);

    // 2. Rotated duplicate key keeps FIFO.
    const rot = signal(['x', 'a', 'b', 'a']);
    const r2 = env.mount(() => <p><For each={rot.get()}>{(k) => <i>{k()}</i>}</For></p>);
    const b2 = [...r2.container.querySelectorAll('i')];
    rot.set(['a', 'x', 'a', 'b']); flush();
    expectSameNodes([...r2.container.querySelectorAll('i')], [b2[1]!, b2[0]!, b2[3]!, b2[2]!]);

    // 3. Suffix trim [a1, a2] -> [b, a] retains a1 and disposes a2.
    const disposed: string[] = [];
    const trim = signal([{ id: 'a', v: 'a1' }, { id: 'a', v: 'a2' }]);
    const r3 = env.mount(() => (
      <ul>
        <For each={trim.get()} key={(x) => x.id}>
          {(x) => { const init = x().v; onCleanup(() => disposed.push(init)); return <li data-init={init}>{x().v}</li>; }}
        </For>
      </ul>
    ));
    flush();
    const [a1Node] = [...r3.container.querySelectorAll('li')];
    trim.set([{ id: 'b', v: 'b1' }, { id: 'a', v: 'a-kept' }]); flush();
    const afterTrim = [...r3.container.querySelectorAll('li')];
    expect(afterTrim[1]).toBe(a1Node);
    expect([afterTrim[1]?.getAttribute('data-init'), disposed]).toEqual(['a1', ['a2']]);

    // 4. Duplicate insert before suffix [b, a1] -> [a, a] retains a1 at index 0.
    const ins = signal([{ id: 'b', v: 'b1' }, { id: 'a', v: 'a1' }]);
    const r4 = env.mount(() => <ul><For each={ins.get()} key={(x) => x.id}>{(x) => <li>{x().v}</li>}</For></ul>);
    flush();
    const origA1 = r4.container.querySelectorAll('li')[1]!;
    ins.set([{ id: 'a', v: 'a-first' }, { id: 'a', v: 'a-second' }]); flush();
    const afterIns = [...r4.container.querySelectorAll('li')];
    expect(afterIns[0]).toBe(origA1);
    expect(afterIns[1]).not.toBe(origA1);

    // 5. End-for-end swap with duplicates in middle and unique swap fast path.
    const dupSwap = signal([{ id: 'a', v: 'a1' }, { id: 'c', v: 'c1' }, { id: 'b', v: 'b1' }, { id: 'a', v: 'a2' }, { id: 'b', v: 'b2' }]);
    const r5 = env.mount(() => <ul><For each={dupSwap.get()} key={(x) => x.id}>{(x) => <li>{x().v}</li>}</For></ul>);
    flush();
    const [sa1, sc1, sb1, sa2, sb2] = [...r5.container.querySelectorAll('li')];
    dupSwap.set([{ id: 'b', v: 'b-0' }, { id: 'c', v: 'c-1' }, { id: 'a', v: 'a-2' }, { id: 'b', v: 'b-3' }, { id: 'a', v: 'a-4' }]); flush();
    expectSameNodes([...r5.container.querySelectorAll('li')], [sb1!, sc1!, sa1!, sb2!, sa2!]);

    const uniq = signal(['a', 'b', 'c']);
    const r6 = env.mount(() => <ul><For each={uniq.get()} key={(x) => x}>{(x) => <li>{x()}</li>}</For></ul>);
    flush();
    const [na, nb, nc] = [...r6.container.querySelectorAll('li')];
    uniq.set(['c', 'b', 'a']); flush();
    expectSameNodes([...r6.container.querySelectorAll('li')], [nc!, nb!, na!]);
  });

  it('handles disposal, function items, NaN single-row, snippet settlement, error recovery, and branch transition scoping', () => {
    const dList = signal([1, 2, 3]), disposed: number[] = [];
    const r1 = env.mount(() => <For each={dList.get()}>{(n) => (onCleanup(() => disposed.push(n())), <i>{n()}</i>)}</For>);
    dList.set([1, 3]); flush(); expect(disposed).toEqual([2]);
    r1.unmount(); expect(disposed.sort()).toEqual([1, 2, 3]);

    // Function items stored without invocation.
    const f1 = vi.fn(() => 'one'), f2 = vi.fn(() => 'two');
    const fnList = signal<Array<() => string>>([f1]);
    const r2 = env.mount(() => <p><For each={fnList.get()} key={(_, i) => i}>{(fn) => <i>{fn()()}</i>}</For></p>);
    expect([text(r2.container), f1.mock.calls.length]).toEqual(['one', 1]);
    fnList.set([f2]); flush();
    expect([text(r2.container), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['two', 1, 1]);

    // Single row with NaN key reused; snippet returned by row settles outside branch scope.
    const nanList = signal([{ k: Number.NaN, label: 'first' }]);
    const r3 = env.mount(() => <ul><For each={nanList.get()} key={(x) => x.k}>{(item) => <li>{item().label}</li>}</For></ul>);
    const li = r3.container.querySelector('li');
    nanList.set([{ k: Number.NaN, label: 'second' }]); flush();
    expect(r3.container.querySelector('li')).toBe(li);
    expect(text(r3.container)).toBe('second');

    const introSpy = vi.fn(() => ({ duration: 0 }));
    const ids = signal([1]);
    const r4 = env.mount(() => <ul><For each={ids.get()}>{(n) => () => <li in:introSpy={{}}>{n()}</li>}</For></ul>);
    ids.set([1, 2]); flush();
    expect([introSpy.mock.calls.length, text(r4.container)]).toEqual([0, '12']);

    // Nested Show transitions inside For rows do not leak to row outros; fallback transitions scope inside enterBranch(ran, false).
    const rows = signal([1, 2]), showInner = signal(true), outSpy = vi.fn();
    const fastOut = () => (outSpy(), { duration: 0 });
    const r5 = env.mount(() => <ul><For each={rows.get()}>{(id) => <li><Show when={showInner.get()}><span out:fastOut={{}}>{id()}</span></Show></li>}</For></ul>);
    showInner.set(false); flush();
    expect([outSpy.mock.calls.length, r5.container.querySelectorAll('li').length, r5.container.querySelectorAll('span').length]).toEqual([2, 2, 0]);
    rows.set([1]); flush();
    expect([outSpy.mock.calls.length, r5.container.querySelectorAll('li').length]).toEqual([2, 1]);

    const outer = signal(true), forItems = signal<string[]>([]), idxItems = signal<string[]>(['a']), events: string[] = [];
    const spyT = (tag: string) => (_: Element, __: unknown, opts: { direction: string }) => (events.push(`${tag}:${opts.direction}`), { duration: 10, css: () => '' });
    const forSpy = spyT('for'), idxSpy = spyT('idx');
    env.mount(() => (
      <Show when={outer.get()}>
        {() => (
          <div>
            <For each={forItems.get()} key={(x) => x} fallback={<span transition:forSpy={{}}>for-empty</span>}>{(x) => <b>{x()}</b>}</For>
            <Index each={idxItems.get()} fallback={<span in:idxSpy={{}}>idx-empty</span>}>{(x) => <i>{x()}</i>}</Index>
          </div>
        )}
      </Show>
    ));
    flush(); expect(events).toEqual([]);
    idxItems.set([]); flush(); expect(events).toEqual(['idx:in']);
    forItems.set(['x']); flush(); events.length = 0;
    outer.set(false); flush(); expect(events).toEqual([]);

    // Reactive fallback in For/Index starting empty skips intro on mount, then plays intro when its node swaps while empty.
    const fbStep = signal<'first' | 'second'>('first');
    const fbEvents: string[] = [];
    const fbSpy = (tag: string) => (_: Element, __: unknown, opts: { direction: string }) => (fbEvents.push(`${tag}:${opts.direction}`), { duration: 10, css: () => '' });
    const mkFb = (tag: string) => {
      const spy = fbSpy(tag);
      return {
        get node() {
          const el = document.createElement('span');
          el.textContent = fbStep.get();
          transition(el, spy, undefined, 1);
          return el;
        },
      };
    };
    const forFb = mkFb('for'), idxFb = mkFb('idx');
    const rFb = env.mount(() => (
      <div>
        <For each={[] as string[]} key={(x) => x} fallback={forFb.node}>{(x) => <b>{x()}</b>}</For>
        <Index each={[] as string[]} fallback={idxFb.node}>{(x) => <i>{x()}</i>}</Index>
      </div>
    ));
    flush();
    expect(fbEvents).toEqual([]);
    expect(text(rFb.container)).toBe('firstfirst');
    fbStep.set('second');
    flush();
    expect(fbEvents).toEqual(['for:in', 'idx:in']);
    expect(text(rFb.container)).toBe('secondsecond');

    // Mid-append row error & throwing fallback recovery.
    const errList = signal<string[]>(['a']), showFb = signal(true);
    let throwFb = false;
    const r6 = env.mount(() => (
      <ul>
        <For
          each={errList.get()}
          fallback={(() => {
            if (!showFb.get()) return undefined;
            if (throwFb) throw new Error('fallback boom');
            return <li>empty</li>;
          })()}
        >
          {(k) => { if (k() === 'bad') throw new Error('row boom'); return <li>{k()}</li>; }}
        </For>
      </ul>
    ));
    errList.set(['a', 'b', 'bad']); expect(() => flush()).toThrow('row boom');
    errList.set(['a', 'b']); flush(); expect(text(r6.container)).toBe('ab');
    throwFb = true; errList.set([]); expect(() => flush()).toThrow('fallback boom');
    showFb.set(false); throwFb = false; errList.set([]); flush();
    expect(text(r6.container)).toBe('');
  });
});

describe('Index & deep() arrays', () => {
  it('keeps rows by position, skips DOM churn on same-length/empty updates, caches output ref, and recovers on partial errors', () => {
    const l1 = signal(['a', 'b']);
    const r1 = env.mount(() => <p><Index each={l1.get()}>{(x, i) => <i>{i}{x()}</i>}</Index></p>);
    const first = r1.container.querySelector('i');
    l1.set(['z', 'b', 'c']); flush();
    expect(text(r1.container)).toBe('0z1b2c');
    expect(r1.container.querySelector('i')).toBe(first);
    l1.set(['q']); flush(); expect(text(r1.container)).toBe('0q');

    const f1 = vi.fn(() => 'f1'), f2 = vi.fn(() => 'f2'), l2 = signal<Array<() => string>>([]), disposed: number[] = [];
    const r2 = env.mount(() => (
      <p><Index each={l2.get()} fallback={<em>empty</em>}>{(fn, i) => (onCleanup(() => disposed.push(i)), <i>{fn()()}</i>)}</Index></p>
    ));
    const p = r2.container.querySelector('p')!;
    const ins = env.spyOn(p, 'insertBefore'), rem = env.spyOn(p, 'removeChild');
    l2.set([]); flush(); expect(ins).not.toHaveBeenCalled();
    l2.set([f1, f2]); flush(); expect([text(p), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['f1f2', 1, 1]);
    ins.mockClear(); rem.mockClear();
    l2.set([f2, f1]); flush();
    expect([text(p), ins.mock.calls.length, rem.mock.calls.length, f1.mock.calls.length, f2.mock.calls.length]).toEqual(['f2f1', 0, 0, 2, 2]);
    l2.set([f1]); flush(); expect(disposed).toEqual([1]);
    l2.set([]); flush(); expect([disposed, text(p)]).toEqual([[1, 0], 'empty']);

    // Same cached array reference on same-length and empty-to-empty updates.
    const l3 = signal<string[]>([]);
    const reader = Index({ get each() { return l3.get(); }, fallback: 'empty', children: (item) => item }) as () => unknown[];
    const seen = env.watch(() => reader());
    const emptyArr = reader();
    expect(seen[0]).toBe(emptyArr);
    l3.set([]); flush(); expect(reader()).toBe(emptyArr); expect(seen).toHaveLength(1);
    l3.set(['a', 'b']); flush();
    const twoArr = reader();
    expect(twoArr).not.toBe(emptyArr); expect(seen).toHaveLength(2);
    l3.set(['x', 'y']); flush(); expect(reader()).toBe(twoArr); expect(seen).toHaveLength(2);

    // Partial creation failure recovers cleanly.
    const l4 = signal<string[]>([]);
    const r4 = env.mount(() => (
      <p><Index each={l4.get()} fallback={<em>empty</em>}>{(item, i) => { if (item() === 'boom') throw new Error(`row ${i}`); return <i>{item()}</i>; }}</Index></p>
    ));
    l4.set(['ok', 'boom']); expect(() => flush()).toThrow('row 1');
    l4.set(['ok']); flush();
    expect([text(r4.container), r4.container.querySelector('em'), r4.container.querySelector('i')?.textContent]).toEqual(['ok', null, 'ok']);
  });

  it('For and Index follow in-place deep() mutations and keyed For tracks deep() key changes', () => {
    const list = deep(['a']);
    const r1 = env.mount(() => (
      <div>
        <ul><For each={list}>{(x) => <li>{x()}</li>}</For></ul>
        <ol><Index each={list}>{(x) => <li>{x()}</li>}</Index></ol>
      </div>
    ));
    const ul = r1.container.querySelector('ul')!, ol = r1.container.querySelector('ol')!;
    list.push('b'); flush(); expect([text(ul), text(ol)]).toEqual(['ab', 'ab']);
    list[0] = 'c'; flush(); expect([text(ul), text(ol)]).toEqual(['cb', 'cb']);
    list.splice(0, 1); flush(); expect([text(ul), text(ol)]).toEqual(['b', 'b']);

    const keyed = deep([{ id: 1, name: 'a' }]);
    const made = vi.fn();
    const r2 = env.mount(() => <ul><For each={keyed} key={(r) => r.id}>{(r) => (made(), <li>{r().name}</li>)}</For></ul>);
    keyed[0]!.id = 2; flush();
    expect([made.mock.calls.length, text(r2.container)]).toEqual([2, 'a']);
  });
});

describe('Portal', () => {
  it('mounts/unmounts cleanly, preserves mount siblings, supports reactive mount moves, and cleans up on throw or self-disposal', () => {
    const m1 = env.bodyDiv('before ');
    const shown = signal(true), label = signal('one');
    const r1 = env.mount(() => (
      <Show when={shown.get()}><Portal mount={m1}><b>{label.get()}</b><i>{label.get()}</i></Portal></Show>
    ));
    m1.append(' after');
    expect(m1.textContent).toBe('before oneone after');
    label.set('two'); flush(); expect(m1.textContent).toBe('before twotwo after');
    shown.set(false); flush(); expect(m1.textContent).toBe('before  after');
    shown.set(true); flush(); expect(m1.textContent).toBe('before  aftertwotwo');
    r1.unmount(); expect(m1.textContent).toBe('before  after');

    // Reactive mount move.
    const t1 = env.bodyDiv(), t2 = env.bodyDiv(), target = signal<Node>(t1);
    const r2 = env.mount(() => <Portal mount={target.get()}><b>moved</b></Portal>);
    expect([t1.textContent, t2.textContent]).toEqual(['moved', '']);
    target.set(t2); flush();
    expect([t1.childNodes.length, t2.textContent]).toEqual([0, 'moved']);
    r2.unmount(); expect(t2.childNodes).toHaveLength(0);

    // Throwing child cleans up markers, partial DOM, and child cleanups.
    const mErr = env.bodyDiv('stay');
    const cleaned = vi.fn();
    const Good = () => (onCleanup(cleaned), <b>partial</b>);
    const Bad = () => { throw new Error('portal boom'); };
    expect(() => env.mount(() => <Portal mount={mErr}><Good /><Bad /></Portal>)).toThrow('portal boom');
    expect([cleaned.mock.calls.length, mErr.childNodes.length, mErr.textContent]).toEqual([1, 1, 'stay']);

    // Synchronous mid-normalize and effect-driven self-disposal leave zero leaked nodes.
    const mSelf = env.bodyDiv();
    let disposeRoot!: () => void;
    expect(() => {
      createRoot((d) => {
        disposeRoot = d;
        const killer = () => (disposeRoot(), Object.assign(document.createElement('span'), { className: 'leaked' }));
        Portal({ mount: mSelf, children: [document.createElement('i'), killer] as unknown as JSX.Element });
      });
    }).not.toThrow();
    expect([mSelf.querySelector('.leaked'), mSelf.childNodes.length]).toEqual([null, 0]);

    const open = signal(true);
    const SelfDisposing = () => (effect(() => open.set(false)), <div class="ephemeral">gone</div>);
    env.mount(() => <Show when={open.get()}>{() => <Portal mount={mSelf}><SelfDisposing /></Portal>}</Show>);
    expect(() => flush()).not.toThrow();
    expect([mSelf.querySelector('.ephemeral'), mSelf.childNodes.length]).toEqual([null, 0]);
  });

  it('cancels outgoing nodes on unmount and cleans up owned content even when start or end markers are detached', async () => {
    const slow = () => ({ duration: 50, css: (t: number) => `opacity: ${t}` });
    const m0 = env.bodyDiv('keep'), s0 = signal(true);
    const r0 = env.mount(() => <Portal mount={m0}><Show when={s0.get()}><b out:slow={{}}>leaving</b></Show></Portal>);
    s0.set(false); flush();
    expect(m0.querySelector('b')).not.toBeNull();
    r0.unmount();
    expect([m0.querySelector('b'), m0.textContent]).toEqual([null, 'keep']);
    await new Promise((r) => setTimeout(r, 80));
    expect(m0.textContent).toBe('keep');

    // Start marker detached externally.
    const m1 = env.bodyDiv('before '), s1 = signal(true);
    const r1 = env.mount(() => <Portal mount={m1}><Show when={s1.get()}><b out:slow={{}}>leaving</b></Show><i>live</i></Portal>);
    m1.append(' after');
    s1.set(false); flush();
    expect(m1.querySelector('b')).not.toBeNull();
    m1.childNodes[1]!.remove();
    r1.unmount();
    expect([m1.querySelector('b'), m1.querySelector('i'), [...m1.childNodes].filter((n) => n.nodeType === 8).length, m1.textContent]).toEqual([null, null, 0, 'before  after']);

    // End marker detached externally.
    const m2 = env.bodyDiv('before ');
    const r2 = env.mount(() => <Portal mount={m2}><b>owned</b></Portal>);
    const sibling = m2.appendChild(document.createElement('span'));
    sibling.textContent = 'keep-me';
    sibling.previousSibling!.remove();
    r2.unmount();
    expect(m2.querySelector('b')).toBeNull();
    expect(m2.querySelector('span')).toBe(sibling);
    expect([[...m2.childNodes].filter((n) => n.nodeType === 8).length, m2.textContent]).toEqual([0, 'before keep-me']);
  });
});
