// @vitest-environment happy-dom
// Control flow test suite: Show, Switch/Match, Key, Dynamic, For, Index, Portal, focus, FIFO duplicates, error/cleanup recovery, and single-node outros.
import { describe, expect, it, vi } from 'vitest';
import { createRoot, Dynamic, For, Index, Key, Match, Portal, Show, Switch, deep, effect, flush, onCleanup, onMount, signal } from 'fw';
import { transition } from 'fw/internal';
import { insert, setLeave } from './dom';
import { expectSameNodes, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const text = (el: Element) => el.textContent;

describe('Show, Switch, Key, Dynamic & conditionals', () => {
  it('Show, Switch, Key, JSX conditionals/&&, Dynamic refs, reactive fallbacks, and transition error recovery', () => {
    const v = signal<number | null>(1), created = vi.fn(), disposed = vi.fn();
    const Inner = (p: { v: () => number }) => (created(), onCleanup(disposed), <b>{p.v()}</b>);
    const r1 = env.mount(() => <div><Show when={v.get()} fallback={<i>none</i>}>{(n) => <Inner v={n} />}</Show></div>);
    expect(text(r1.container)).toBe('1');
    const b = r1.container.querySelector('b');
    v.set(2); flush(); expect([text(r1.container), created.mock.calls.length]).toEqual(['2', 1]); expect(r1.container.querySelector('b')).toBe(b);
    v.set(null); flush(); expect([text(r1.container), disposed.mock.calls.length]).toEqual(['none', 1]);

    const kv = signal('a'), r2 = env.mount(() => <Show when={kv.get()} keyed>{(x) => <b>{x()}</b>}</Show>);
    const kb = r2.container.querySelector('b');
    kv.set('b'); flush(); expect(text(r2.container)).toBe('b'); expect(r2.container.querySelector('b')).not.toBe(kb);

    const rows = signal([1, 2, 3]), flag = signal(true), runs: number[] = [];
    const r3 = env.mount(() => (
      <ul><For each={rows.get()}>{(r) => <li><Show when={flag.get()}>{() => (effect(() => void runs.push(r() * (flag.get() ? 1 : -1))), <span>{r()}</span>)}</Show></li>}</For></ul>
    ));
    flush(); expect(runs).toEqual([1, 2, 3]);
    rows.set([1, 3]); flush(); flag.set(false); flush();
    expect([runs, r3.container.querySelectorAll('span').length]).toEqual([[1, 2, 3], 0]);

    const n = signal(1), made = vi.fn(), Big = () => (made(), <b>big</b>);
    const r4 = env.mount(() => <div>{n.get() > 5 ? <Big /> : n.get() > 2 ? 'mid' : <i>{n.get()}</i>}</div>);
    expect(text(r4.container)).toBe('1');
    n.set(2); flush(); expect(text(r4.container)).toBe('2');
    n.set(3); flush(); expect(text(r4.container)).toBe('mid');
    n.set(6); flush(); n.set(7); flush(); expect(made).toHaveBeenCalledTimes(1);

    const t = signal('a'), fMade = vi.fn(), C = () => (fMade(), <b />), Frag = () => <>{t.get()}{t.get() !== 'zzz' && <C />}</>;
    env.mount(() => <div><Frag /></div>);
    t.set('b'); flush(); t.set('c'); flush(); expect(fMade).toHaveBeenCalledTimes(1);

    const outer = signal(true), count = signal(1), staticZero = 0;
    let childMounts = 0;
    const Child = () => (childMounts++, <span class="child">ok</span>);
    const r5 = env.mount(() => (
      <div>
        <section class="nested-ternary">{outer.get() && (count.get() ? <Child /> : <em class="alt">no</em>)}</section>
        <section class="nested-and">{outer.get() ? count.get() && <b class="kept">yes</b> : <i class="off">off</i>}</section>
        <section class="static-zero">{staticZero && <u class="never">nope</u>}</section>
      </div>
    ));
    flush();
    const firstChild = r5.container.querySelector('.child'), firstKept = r5.container.querySelector('.kept');
    expect(firstChild).not.toBeNull(); expect(firstKept).not.toBeNull();
    expect([childMounts, r5.container.querySelector('.static-zero')?.textContent]).toEqual([1, '']);
    count.set(2); flush();
    expect(r5.container.querySelector('.child')).toBe(firstChild);
    expect(r5.container.querySelector('.kept')).toBe(firstKept);
    expect(childMounts).toBe(1);
    count.set(0); flush();
    expect([r5.container.querySelector('.nested-ternary')?.textContent, r5.container.querySelector('.nested-and')?.textContent]).toEqual(['no', '']);

    const sw = signal(1);
    const rSw = env.mount(() => <Switch fallback={<i>other</i>}><Match when={sw.get() === 1}>one</Match><Match when={sw.get() === 2}>two</Match></Switch>);
    expect(text(rSw.container)).toBe('one');
    sw.set(2); flush(); expect(text(rSw.container)).toBe('two');
    sw.set(3); flush(); expect(text(rSw.container)).toBe('other');

    const k = signal('a'), other = signal(0), kMade = vi.fn(), KC = () => (kMade(), <b>{other.get()}</b>), keyArgCounts: number[] = [];
    env.mount(() => <Key when={k.get()}>{function () { keyArgCounts.push(arguments.length); return <KC />; }}</Key>);
    other.set(1); flush(); expect(kMade).toHaveBeenCalledTimes(1);
    k.set('b'); flush(); expect([kMade.mock.calls.length, keyArgCounts]).toEqual([2, [0, 0]]);

    const tag = signal<'button' | 'a'>('button'), elRef = signal<Element | undefined>(undefined), cbSeen: string[] = [];
    const rDyn = env.mount(() => <Dynamic component={tag.get()} ref={elRef}>go</Dynamic>);
    flush(); expect(elRef.peek()?.tagName).toBe('BUTTON');
    tag.set('a'); flush(); expect(elRef.peek()?.tagName).toBe('A');
    rDyn.unmount(); expect(elRef.peek()).toBeUndefined();
    env.mount(() => <Dynamic component="span" ref={(el: Element) => cbSeen.push(el.tagName)}>hi</Dynamic>);
    flush(); expect(cbSeen).toEqual(['SPAN']);
    let refReads = 0, getterEl: Element | undefined;
    const rDynGetter = env.mount(() => Dynamic({
      component: 'span',
      get ref() { refReads++; return (el: Element) => { getterEl = el; }; },
      children: 'once',
    }));
    flush();
    expect([refReads, getterEl]).toEqual([1, rDynGetter.container.querySelector('span')]);

    // Direct reactive fallbacks & throwing fallback recovery.
    const ok = signal(false), mode = signal<'a' | 'none'>('none'), msg = signal('loading'), alt = signal(false);
    let showFbDisposed = 0, switchFbDisposed = 0;
    const ShowFb = (p: { label: string }) => (onCleanup(() => showFbDisposed++), <span class="show-fb">{p.label}</span>);
    const SwitchFb = (p: { label: string }) => (onCleanup(() => switchFbDisposed++), <span class="switch-fb">{p.label}</span>);
    const items = signal<string[]>([]), emptyText = signal('nothing yet');
    const rFb = env.mount(() => (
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
    const q = (s: string) => rFb.container.querySelector(s)?.textContent;
    expect([q('.show-prim'), q('.switch-prim'), q('.show-first'), q('.switch-first'), q('.for-box'), q('.idx-box')]).toEqual(['loading', 'loading', 'first', 's1', 'nothing yet', 'nothing yet']);
    msg.set('still loading'); alt.set(true); emptyText.set('filtered to 0'); flush();
    expect([q('.show-prim'), q('.switch-prim'), q('.show-fb'), q('.switch-fb'), q('.for-box'), q('.idx-box')]).toEqual(['still loading', 'still loading', 'second', 's2', 'filtered to 0', 'filtered to 0']);
    ok.set(true); mode.set('a'); items.set([]); flush();
    expect([q('.show-main'), q('.switch-a'), q('.for-box')]).toEqual(['main', 'A', 'filtered to 0']);
    expect(showFbDisposed).toBeGreaterThanOrEqual(1); expect(switchFbDisposed).toBeGreaterThanOrEqual(1);
    items.set(['one']); flush(); expect(rFb.container.querySelectorAll('.for-item')).toHaveLength(1);
    emptyText.set('back to empty'); items.set([]); flush(); expect([q('.for-box'), q('.idx-box')]).toEqual(['back to empty', 'back to empty']);

    const errList = signal<string[]>([]), boom = signal(true);
    env.root(() => {
      const listMemo = For({
        get each() { return errList.get(); },
        key: (x) => x,
        get fallback() { if (boom.get()) throw new Error('fallback boom'); return document.createTextNode('recovered'); },
        children: (x) => document.createTextNode(x()),
      }) as unknown as () => Array<() => Node>;
      expect(() => listMemo()).toThrow('fallback boom');
      boom.set(false); errList.set(['x']); expect(listMemo()).toHaveLength(1);
      errList.set([]); const nodes = listMemo(); expect(nodes).toHaveLength(1); expect(nodes[0]!().textContent).toBe('recovered');
    });

    // Show clears prior branch transitions before throwing so recovery does not double-run outros.
    const tMode = signal<'a' | 'throw' | 'b'>('a');
    let leaveCalls = 0, leaveWrites = 0, leaveVal: unknown;
    const outFn = () => (leaveCalls++, { duration: 0 });
    const rTr = env.mount(() => (
      <div>
        <Show when={tMode.get()} keyed>
          {(val) => {
            if (val() === 'throw') throw new Error('branch-boom');
            if (val() === 'b') return <em>b</em>;
            const el = <b>a</b> as unknown as HTMLElement;
            transition(el, outFn, undefined, 2);
            return el;
          }}
        </Show>
      </div>
    ));
    flush();
    Object.defineProperty(rTr.container.querySelector('b')!, '$$leave', {
      configurable: true, get: () => leaveVal, set: (fn) => { if (typeof fn === 'function') leaveWrites++; leaveVal = fn; },
    });
    tMode.set('throw'); expect(() => flush()).toThrow('branch-boom'); expect([leaveWrites, leaveCalls]).toEqual([1, 0]);
    tMode.set('b'); flush(); expect([leaveWrites, leaveCalls, text(rTr.container)]).toEqual([1, 1, 'b']);
  });
});

describe('For', () => {
  const mk = (id: number, label = `L${id}`) => ({ id, label });
  const setup = (initial: { id: number; label: string }[]) => {
    const list = signal(initial);
    const r = env.mount(() => <ul><For each={list.get()} key={(x) => x.id} fallback={<li>empty</li>}>{(item, i) => <li>{i()}:{item().label}</li>}</For></ul>);
    return { list, ...r, ul: r.container.querySelector('ul')!, lis: () => [...r.container.querySelectorAll('li')] };
  };

  it('reuses nodes by key, fast-paths all edits/rotates/swaps/replaces, minimizes moves, and passes random reorders', () => {
    const items = [1, 2, 3, 4, 5].map((id) => mk(id)), s0 = setup(items), before = s0.lis();
    s0.list.set([items[4]!, items[1]!, items[2]!, items[3]!, items[0]!]); flush();
    expectSameNodes(s0.lis(), [before[4]!, before[1]!, before[2]!, before[3]!, before[0]!]);
    expect(text(s0.container)).toBe('0:L51:L22:L33:L44:L1');
    s0.list.set([{ id: 5, label: 'five' }, ...s0.list.peek().slice(1)]); flush();
    expect(s0.lis()[0]).toBe(before[4]); expect(s0.lis()[0]!.textContent).toBe('0:five');
    s0.list.set([]); flush(); expect(text(s0.container)).toBe('empty');
    s0.list.set(items.slice(0, 2)); flush(); expect(text(s0.container)).toBe('0:L11:L2');

    const items20 = Array.from({ length: 20 }, (_, i) => mk(i, String(i))), s20 = setup(items20);
    const spy = env.spyOn(s20.ul, 'insertBefore'), next = items20.slice();
    [next[1], next[18]] = [next[18]!, next[1]!];
    s20.list.set(next); flush();
    expect(spy).toHaveBeenCalledTimes(2);
    expect(text(s20.container)).toBe(next.map((x, i) => `${i}:${x.label}`).join(''));

    const items30 = Array.from({ length: 30 }, (_, i) => mk(i, String(i))), s30 = setup(items30);
    let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    for (let round = 0; round < 20; round++) {
      const n = items30.filter(() => rand() > 0.3).sort(() => rand() - 0.5);
      s30.list.set(n); flush();
      expect(s30.lis().map((li) => li.textContent)).toEqual(n.map((x, i) => `${i}:${x.label}`));
    }

    const s = setup([mk(2), mk(3)]), orig = s.lis();
    s.list.set([mk(2), mk(3), mk(5), mk(6)]); flush(); expectSameNodes(s.lis().slice(0, 2), orig); expect(text(s.container)).toBe('0:L21:L32:L53:L6');
    const bp = s.lis(); s.list.set([mk(0), mk(1), mk(2), mk(3), mk(5), mk(6)]); flush(); expectSameNodes(s.lis().slice(2), bp);
    const bm = s.lis(); s.list.set([mk(0), mk(1), mk(2), mk(3), mk(4), mk(5), mk(6)]); flush();
    expectSameNodes(s.lis().slice(0, 4), bm.slice(0, 4)); expectSameNodes(s.lis().slice(5), bm.slice(4));
    const br = s.lis(); s.list.set([mk(0), mk(1), mk(5), mk(6)]); flush(); expectSameNodes(s.lis(), [br[0]!, br[1]!, br[5]!, br[6]!]);
    s.list.set([mk(5)]); flush(); expectSameNodes(s.lis(), [br[5]!]);

    const items100 = Array.from({ length: 100 }, (_, i) => mk(i, `r${i}`)), s100 = setup(items100), b100 = s100.lis();
    const ins = env.spyOn(s100.ul, 'insertBefore'), rep = env.spyOn(s100.ul, 'replaceChild'), rem = env.spyOn(s100.ul, 'removeChild');
    s100.list.set(items100.map((x, i) => (i % 10 === 0 ? mk(x.id, `u${i}`) : x))); flush();
    expect([ins.mock.calls.length, rep.mock.calls.length, rem.mock.calls.length]).toEqual([0, 0, 0]);
    expectSameNodes(s100.lis(), b100);
    expect([s100.lis()[0]!.textContent, s100.lis()[10]!.textContent, s100.lis()[1]!.textContent]).toEqual(['0:u0', '10:u10', '1:r1']);

    const sf = setup([mk(1), mk(2), mk(3), mk(4), mk(5)]), fIns = env.spyOn(sf.ul, 'insertBefore'), fRep = env.spyOn(sf.ul, 'replaceChild');
    const bSwap = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bSwap[0]!, bSwap[2]!, bSwap[1]!, bSwap[3]!, bSwap[4]!]);
    fIns.mockClear(); const bRotR = sf.lis(); sf.list.set([mk(1), mk(4), mk(3), mk(2), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotR[0]!, bRotR[3]!, bRotR[1]!, bRotR[2]!, bRotR[4]!]);
    fIns.mockClear(); const bRotL = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotL[0]!, bRotL[2]!, bRotL[3]!, bRotL[1]!, bRotL[4]!]);
    fRep.mockClear(); const bRep = sf.lis(); sf.list.set([mk(1), mk(3), mk(99), mk(4), mk(5)]); flush();
    expect(fRep).toHaveBeenCalledTimes(1); expect(sf.lis()[0]).toBe(bRep[0]); expect(sf.lis()[2]).not.toBe(bRep[2]); expect(sf.lis()[2]!.textContent).toBe('2:L99');
    const bFull = sf.lis(); sf.list.set([mk(10), mk(11), mk(12)]); flush();
    const aFull = sf.lis(); expect(aFull).toHaveLength(3); for (const node of aFull) expect(bFull).not.toContain(node);
    expect(text(sf.container)).toBe('0:L101:L112:L12');
  });

  it('preserves focus across moves/redirection, FIFO duplicate keys, and NaN/-0/+0 SameValueZero keys', () => {
    const list1 = signal([1, 2, 3]), r1 = env.mount(() => <div><For each={list1.get()}>{(n) => <button>{n()}</button>}</For></div>);
    const third = r1.container.querySelectorAll('button')[2]!; third.focus();
    list1.set([3, 1, 2]); flush();
    expect(r1.container.querySelectorAll('button')[0]).toBe(third); expect(document.activeElement).toBe(third);

    const list2 = signal([1, 2, 3, 4, 5]);
    const r2 = env.mount(() => <section><button id="outside">outside</button><ul><For each={list2.get()}>{(n) => <li><input value={String(n())} /></li>}</For></ul></section>);
    const outside = r2.container.querySelector<HTMLButtonElement>('#outside')!, ul = r2.container.querySelector('ul')!;
    const rowSpies = [...ul.querySelectorAll('li')].map((li) => env.spyOn(li, 'contains')), parentSpy = env.spyOn(ul, 'contains');
    outside.focus(); list2.set([5, 3, 1, 4, 2]); flush();
    expect(parentSpy).toHaveBeenCalledTimes(1); expect(document.activeElement).toBe(outside);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();
    parentSpy.mockClear(); list2.set([2, 3, 1, 4, 5]); flush(); expect(parentSpy).toHaveBeenCalledTimes(1);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();
    parentSpy.mockClear(); outside.blur(); list2.set([5, 3, 1, 4, 2]); flush(); expect(parentSpy).not.toHaveBeenCalled();
    ul.tabIndex = -1; ul.focus(); parentSpy.mockClear(); list2.set([2, 3, 1, 4, 5]); flush();
    expect(parentSpy).not.toHaveBeenCalled(); expect(document.activeElement).toBe(ul);
    parentSpy.mockClear(); outside.focus(); list2.set([2, 3, 1, 4, 5, 6]); flush(); list2.set([2, 3, 1, 4, 5]); flush(); expect(parentSpy).not.toHaveBeenCalled();
    const targetInput = ul.querySelectorAll('input')[0]!; targetInput.focus();
    list2.set([5, 3, 1, 4, 2]); flush(); expect(document.activeElement).toBe(targetInput);
    list2.set([4, 2, 5, 1, 3]); flush(); expect(document.activeElement).toBe(targetInput);
    const doomed = ul.querySelectorAll('input')[0]!; doomed.focus(); list2.set([3, 1, 5, 2]); flush(); expect(document.activeElement).not.toBe(doomed);

    const list3 = signal(['A', 'M', 'B']), r3 = env.mount(() => <ul><For each={list3.get()}>{(id) => <li><input data-id={id()} /></li>}</For></ul>);
    const inputA = r3.container.querySelector<HTMLInputElement>('input[data-id="A"]')!, inputB = r3.container.querySelector<HTMLInputElement>('input[data-id="B"]')!;
    inputB.focus(); inputB.addEventListener('focus', () => inputA.focus()); list3.set(['B', 'M', 'A']); flush(); expect(document.activeElement).toBe(inputA);

    // FIFO duplicates across reorders, rotate, suffix trim, insert, and swap.
    const dup = signal(['a', 'b', 'a']), rd1 = env.mount(() => <p><For each={dup.get()}>{(x) => <i>{x()}</i>}</For></p>);
    expect(text(rd1.container)).toBe('aba');
    dup.set(['a', 'a', 'b', 'a']); flush(); expect(text(rd1.container)).toBe('aaba');
    dup.set(['a', 'x', 'a', 'b', 'y', 'a']); flush(); const b1 = [...rd1.container.querySelectorAll('i')];
    dup.set(['a', 'b', 'a', 'x', 'a', 'y']); flush(); expectSameNodes([...rd1.container.querySelectorAll('i')], [b1[0]!, b1[3]!, b1[2]!, b1[1]!, b1[5]!, b1[4]!]);

    const rot = signal(['x', 'a', 'b', 'a']), rd2 = env.mount(() => <p><For each={rot.get()}>{(k) => <i>{k()}</i>}</For></p>), b2 = [...rd2.container.querySelectorAll('i')];
    rot.set(['a', 'x', 'a', 'b']); flush(); expectSameNodes([...rd2.container.querySelectorAll('i')], [b2[1]!, b2[0]!, b2[3]!, b2[2]!]);

    const disposed: string[] = [], trim = signal([{ id: 'a', v: 'a1' }, { id: 'a', v: 'a2' }]);
    const rd3 = env.mount(() => <ul><For each={trim.get()} key={(x) => x.id}>{(x) => { const init = x().v; onCleanup(() => disposed.push(init)); return <li data-init={init}>{x().v}</li>; }}</For></ul>);
    flush(); const [a1Node] = [...rd3.container.querySelectorAll('li')];
    trim.set([{ id: 'b', v: 'b1' }, { id: 'a', v: 'a-kept' }]); flush();
    const afterTrim = [...rd3.container.querySelectorAll('li')];
    expect(afterTrim[1]).toBe(a1Node); expect([afterTrim[1]?.getAttribute('data-init'), disposed]).toEqual(['a1', ['a2']]);

    const ins = signal([{ id: 'b', v: 'b1' }, { id: 'a', v: 'a1' }]), rd4 = env.mount(() => <ul><For each={ins.get()} key={(x) => x.id}>{(x) => <li>{x().v}</li>}</For></ul>);
    flush(); const origA1 = rd4.container.querySelectorAll('li')[1]!;
    ins.set([{ id: 'a', v: 'a-first' }, { id: 'a', v: 'a-second' }]); flush();
    const afterIns = [...rd4.container.querySelectorAll('li')]; expect(afterIns[0]).toBe(origA1); expect(afterIns[1]).not.toBe(origA1);

    const dupSwap = signal([{ id: 'a', v: 'a1' }, { id: 'c', v: 'c1' }, { id: 'b', v: 'b1' }, { id: 'a', v: 'a2' }, { id: 'b', v: 'b2' }]);
    const rd5 = env.mount(() => <ul><For each={dupSwap.get()} key={(x) => x.id}>{(x) => <li>{x().v}</li>}</For></ul>);
    flush(); const [sa1, sc1, sb1, sa2, sb2] = [...rd5.container.querySelectorAll('li')];
    dupSwap.set([{ id: 'b', v: 'b-0' }, { id: 'c', v: 'c-1' }, { id: 'a', v: 'a-2' }, { id: 'b', v: 'b-3' }, { id: 'a', v: 'a-4' }]); flush();
    expectSameNodes([...rd5.container.querySelectorAll('li')], [sb1!, sc1!, sa1!, sb2!, sa2!]);

    const uniq = signal(['a', 'b', 'c']), rd6 = env.mount(() => <ul><For each={uniq.get()} key={(x) => x}>{(x) => <li>{x()}</li>}</For></ul>);
    flush(); const [na, nb, nc] = [...rd6.container.querySelectorAll('li')];
    uniq.set(['c', 'b', 'a']); flush(); expectSameNodes([...rd6.container.querySelectorAll('li')], [nc!, nb!, na!]);

    // SameValueZero NaN and -0/+0 keys across prefix, swap, and rotate paths.
    const svz = signal<{ k: number; label: string }[]>([{ k: Number.NaN, label: 'nan-0' }, { k: -0, label: 'zero-0' }, { k: 1, label: 'one-0' }]);
    let svzCreated = 0;
    const rSvz = env.mount(() => <ul><For each={svz.get()} key={(x) => x.k}>{(item) => (svzCreated++, <li>{item().label}</li>)}</For></ul>);
    flush(); const [liNan, liZero, liOne] = [...rSvz.container.querySelectorAll('li')]; expect(svzCreated).toBe(3);
    svz.set([{ k: Number.NaN, label: 'nan-1' }, { k: +0, label: 'zero-1' }, { k: 1, label: 'one-1' }]); flush();
    expectSameNodes([...rSvz.container.querySelectorAll('li')], [liNan!, liZero!, liOne!]); expect([svzCreated, text(rSvz.container)]).toEqual([3, 'nan-1zero-1one-1']);
    svz.set([{ k: 1, label: 'one-2' }, { k: 0, label: 'zero-2' }, { k: Number.NaN, label: 'nan-2' }]); flush();
    expectSameNodes([...rSvz.container.querySelectorAll('li')], [liOne!, liZero!, liNan!]); expect(svzCreated).toBe(3);
    svz.set([{ k: Number.NaN, label: 'nan-3' }, { k: 1, label: 'one-3' }, { k: -0, label: 'zero-3' }]); flush();
    expectSameNodes([...rSvz.container.querySelectorAll('li')], [liNan!, liOne!, liZero!]); expect(svzCreated).toBe(3);
  });

  it('handles disposal, function items, NaN single-row, snippet settlement, branch transition scoping, and row/cleanup throw recovery', () => {
    const dList = signal([1, 2, 3]), disposed: number[] = [];
    const r1 = env.mount(() => <For each={dList.get()}>{(n) => (onCleanup(() => disposed.push(n())), <i>{n()}</i>)}</For>);
    dList.set([1, 3]); flush(); expect(disposed).toEqual([2]);
    r1.unmount(); expect(disposed.sort()).toEqual([1, 2, 3]);

    const f1 = vi.fn(() => 'one'), f2 = vi.fn(() => 'two'), fnList = signal<Array<() => string>>([f1]);
    const r2 = env.mount(() => <p><For each={fnList.get()} key={(_, i) => i}>{(fn) => <i>{fn()()}</i>}</For></p>);
    expect([text(r2.container), f1.mock.calls.length]).toEqual(['one', 1]);
    fnList.set([f2]); flush(); expect([text(r2.container), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['two', 1, 1]);

    const nanList = signal([{ k: Number.NaN, label: 'first' }]);
    const r3 = env.mount(() => <ul><For each={nanList.get()} key={(x) => x.k}>{(item) => <li>{item().label}</li>}</For></ul>);
    const li = r3.container.querySelector('li');
    nanList.set([{ k: Number.NaN, label: 'second' }]); flush();
    expect(r3.container.querySelector('li')).toBe(li); expect(text(r3.container)).toBe('second');

    const introSpy = vi.fn(() => ({ duration: 0 })), ids = signal([1]);
    const r4 = env.mount(() => <ul><For each={ids.get()}>{(n) => () => <li in:introSpy={{}}>{n()}</li>}</For></ul>);
    ids.set([1, 2]); flush(); expect([introSpy.mock.calls.length, text(r4.container)]).toEqual([0, '12']);

    const rows = signal([1, 2]), showInner = signal(true), outSpy = vi.fn(), fastOut = () => (outSpy(), { duration: 0 });
    const r5 = env.mount(() => <ul><For each={rows.get()}>{(id) => <li><Show when={showInner.get()}><span out:fastOut={{}}>{id()}</span></Show></li>}</For></ul>);
    showInner.set(false); flush(); expect([outSpy.mock.calls.length, r5.container.querySelectorAll('li').length, r5.container.querySelectorAll('span').length]).toEqual([2, 2, 0]);
    rows.set([1]); flush(); expect([outSpy.mock.calls.length, r5.container.querySelectorAll('li').length]).toEqual([2, 1]);

    const outer = signal(true), forItems = signal<string[]>([]), idxItems = signal<string[]>(['a']), events: string[] = [];
    const spyT = (tag: string) => (_: Element, __: unknown, opts: { direction: string }) => (events.push(`${tag}:${opts.direction}`), { duration: 10, css: () => '' });
    const forSpy = spyT('for'), idxSpy = spyT('idx');
    env.mount(() => (
      <Show when={outer.get()}>{() => (
        <div>
          <For each={forItems.get()} key={(x) => x} fallback={<span transition:forSpy={{}}>for-empty</span>}>{(x) => <b>{x()}</b>}</For>
          <Index each={idxItems.get()} fallback={<span in:idxSpy={{}}>idx-empty</span>}>{(x) => <i>{x()}</i>}</Index>
        </div>
      )}</Show>
    ));
    flush(); expect(events).toEqual([]);
    idxItems.set([]); flush(); expect(events).toEqual(['idx:in']);
    forItems.set(['x']); flush(); events.length = 0;
    outer.set(false); flush(); expect(events).toEqual([]);

    const fbStep = signal<'first' | 'second'>('first'), fbEvents: string[] = [];
    const mkFb = (tag: string) => {
      const spy = (_: Element, __: unknown, opts: { direction: string }) => (fbEvents.push(`${tag}:${opts.direction}`), { duration: 10, css: () => '' });
      return { get node() { const el = Object.assign(document.createElement('span'), { textContent: fbStep.get() }); transition(el, spy, undefined, 1); return el; } };
    };
    const forFb = mkFb('for'), idxFb = mkFb('idx');
    const rFb = env.mount(() => <div><For each={[] as string[]} key={(x) => x} fallback={forFb.node}>{(x) => <b>{x()}</b>}</For><Index each={[] as string[]} fallback={idxFb.node}>{(x) => <i>{x()}</i>}</Index></div>);
    flush(); expect([fbEvents, text(rFb.container)]).toEqual([[], 'firstfirst']);
    fbStep.set('second'); flush(); expect([fbEvents, text(rFb.container)]).toEqual([['for:in', 'idx:in'], 'secondsecond']);

    // Partial-row throw disposal (middle, append, fallback, Index grow) & throwing cleanup recovery + error priority.
    const errList = signal<string[]>(['a']), showFb = signal(true);
    let throwFb = false;
    const r6 = env.mount(() => (
      <ul>
        <For each={errList.get()} fallback={(() => { if (!showFb.get()) return undefined; if (throwFb) throw new Error('fallback boom'); return <li>empty</li>; })()}>
          {(k) => { if (k() === 'bad') throw new Error('row boom'); return <li>{k()}</li>; }}
        </For>
      </ul>
    ));
    errList.set(['a', 'b', 'bad']); expect(() => flush()).toThrow('row boom');
    errList.set(['a', 'b']); flush(); expect(text(r6.container)).toBe('ab');
    throwFb = true; errList.set([]); expect(() => flush()).toThrow('fallback boom');
    showFb.set(false); throwFb = false; errList.set([]); flush(); expect(text(r6.container)).toBe('');

    const cleanups: string[] = [], listM = signal(['a', 'b']);
    let failOn = 'bad';
    const vm = env.mount(() => <div><For each={listM.get()} key={(x) => x}>{(item) => { const v = item(); onCleanup(() => cleanups.push(v)); if (v === failOn) throw new Error(`row:${v}`); return <span>{v}</span>; }}</For></div>);
    flush(); listM.set(['x', 'bad', 'b']); expect(() => flush()).toThrow('row:bad');
    expect(cleanups).toEqual(expect.arrayContaining(['a', 'x']));
    failOn = ''; listM.set(['b', 'c']); flush(); expect(text(vm.container)).toBe('bc');
    vm.unmount(); expect([cleanups.filter((x) => x === 'a').length, cleanups.filter((x) => x === 'x').length]).toEqual([1, 1]);
    expect(cleanups).toEqual(expect.arrayContaining(['b', 'c']));

    const mounted: string[] = [], dispA: string[] = [], appendList = signal(['a']);
    const va = env.mount(() => <div><For each={appendList.get()} key={(x) => x}>{(item) => { const v = item(); onMount(() => void mounted.push(v)); onCleanup(() => void dispA.push(v)); if (v === 'bad') throw new Error('append-boom'); return <span>{v}</span>; }}</For></div>);
    flush(); expect(mounted).toEqual(['a']);
    appendList.set(['a', 'x', 'bad']); expect(() => flush()).toThrow('append-boom');
    expect([dispA, mounted]).toEqual([['bad', 'x'], ['a']]);
    appendList.set(['a', 'ok']); flush(); expect([text(va.container), mounted]).toEqual(['aok', ['a', 'ok']]);

    const idxC: number[] = [], idxM: number[] = [], idxL = signal(['ok']);
    const vi1 = env.mount(() => <div><Index each={idxL.get()}>{(item, i) => { onCleanup(() => idxC.push(i)); onMount(() => void idxM.push(i)); if (item() === 'boom') throw new Error('idx-boom'); return <span>{item()}</span>; }}</Index></div>);
    flush(); expect(idxM).toEqual([0]);
    idxL.set(['ok', 'partial', 'boom']); expect(() => flush()).toThrow('idx-boom');
    expect([idxC, idxM]).toEqual([[2, 1], [0]]);
    idxL.set(['ok', 'good']); flush(); expect([text(vi1.container), idxM]).toEqual(['okgood', [0, 1]]);

    const cleaned: string[] = [];
    let failClean = 'a';
    const cItems = signal(['a', 'b', 'c']);
    const vc = env.mount(() => <div><For each={cItems.get()} key={(x) => x}>{(item) => { const v = item(); onCleanup(() => { cleaned.push(v); if (v === failClean) { failClean = ''; throw new Error(`boom:${v}`); } }); return <span>{v}</span>; }}</For></div>);
    flush();
    cItems.set([]); expect(() => flush()).toThrow('boom:a'); expect([cleaned, text(vc.container)]).toEqual([['a', 'b', 'c'], '']);
    cItems.set(['x', 'y', 'z']); flush(); cleaned.length = 0; failClean = 'y';
    cItems.set(['x']); expect(() => flush()).toThrow('boom:y'); expect([cleaned, text(vc.container)]).toEqual([['y', 'z'], 'x']);
    cItems.set(['x', 'm', 'n', 'w']); flush(); cleaned.length = 0; failClean = 'm';
    cItems.set(['x', 'w']); expect(() => flush()).toThrow('boom:m'); expect([cleaned, text(vc.container)]).toEqual([['m', 'n'], 'xw']);
    failClean = 'x'; cItems.set(['w', 'p', 'q']); expect(() => flush()).toThrow('boom:x');
    cItems.set(['w', 'z']); flush(); expect(text(vc.container)).toBe('wz');

    const idxCleaned: number[] = [];
    let failIdx = 1;
    const idxItems2 = signal(['a', 'b', 'c', 'd']);
    const vi2 = env.mount(() => <div><Index each={idxItems2.get()}>{(item, i) => { onCleanup(() => { idxCleaned.push(i); if (i === failIdx) { failIdx = -1; throw new Error(`idx-cleanup:${i}`); } }); return <span>{item()}</span>; }}</Index></div>);
    flush(); idxItems2.set(['a']); expect(() => flush()).toThrow('idx-cleanup:1');
    expect([idxCleaned, text(vi2.container)]).toEqual([[1, 2, 3], 'a']);
    idxItems2.set(['a', 'e']); flush(); expect(text(vi2.container)).toBe('ae');

    const prio = signal(['a', 'b']);
    let failRow = true;
    const vp = env.mount(() => {
      effect(() => { if (prio.get().length === 1) throw new Error('later-effect-boom'); });
      return <div><For each={prio.get()} key={(x) => x}>{(item) => { const v = item(); onCleanup(() => { if (v === 'b' && failRow) { failRow = false; throw new Error('earlier-cleanup-boom'); } }); return <span>{v}</span>; }}</For></div>;
    });
    flush(); prio.set(['a']); expect(() => flush()).toThrow('earlier-cleanup-boom'); expect(text(vp.container)).toBe('a');
  });
});

describe('Index, deep() arrays, single-node outros & Portal', () => {
  it('Index caches refs/recovers, For/Index follow deep() mutations, and single-node outros survive updates', () => {
    const l1 = signal(['a', 'b']), r1 = env.mount(() => <p><Index each={l1.get()}>{(x, i) => <i>{i}{x()}</i>}</Index></p>);
    const first = r1.container.querySelector('i');
    l1.set(['z', 'b', 'c']); flush(); expect(text(r1.container)).toBe('0z1b2c'); expect(r1.container.querySelector('i')).toBe(first);
    l1.set(['q']); flush(); expect(text(r1.container)).toBe('0q');

    const f1 = vi.fn(() => 'f1'), f2 = vi.fn(() => 'f2'), l2 = signal<Array<() => string>>([]), disposed: number[] = [];
    const p = env.mount(() => <p><Index each={l2.get()} fallback={<em>empty</em>}>{(fn, i) => (onCleanup(() => disposed.push(i)), <i>{fn()()}</i>)}</Index></p>).container.querySelector('p')!;
    const ins = env.spyOn(p, 'insertBefore'), rem = env.spyOn(p, 'removeChild');
    l2.set([]); flush(); expect(ins).not.toHaveBeenCalled();
    l2.set([f1, f2]); flush(); expect([text(p), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['f1f2', 1, 1]);
    ins.mockClear(); rem.mockClear();
    l2.set([f2, f1]); flush(); expect([text(p), ins.mock.calls.length, rem.mock.calls.length, f1.mock.calls.length, f2.mock.calls.length]).toEqual(['f2f1', 0, 0, 2, 2]);
    l2.set([f1]); flush(); expect(disposed).toEqual([1]);
    l2.set([]); flush(); expect([disposed, text(p)]).toEqual([[1, 0], 'empty']);

    const l3 = signal<string[] | undefined>([]), reader = Index({ get each() { return l3.get(); }, fallback: 'empty', children: (item) => item }) as () => unknown[];
    const seen = env.watch(() => reader()), emptyArr = reader();
    expect(seen[0]).toBe(emptyArr);
    l3.set([]); flush(); expect(reader()).toBe(emptyArr); expect(seen).toHaveLength(1);
    l3.set(undefined); flush(); expect(reader()).toBe(emptyArr); expect(seen).toHaveLength(1);
    l3.set([]); flush(); expect(reader()).toBe(emptyArr); expect(seen).toHaveLength(1);
    l3.set(['a', 'b']); flush(); const twoArr = reader(); expect(twoArr).not.toBe(emptyArr); expect(seen).toHaveLength(2);
    l3.set(['x', 'y']); flush(); expect(reader()).toBe(twoArr); expect(seen).toHaveLength(2);

    const l4 = signal<string[]>([]), r4 = env.mount(() => <p><Index each={l4.get()} fallback={<em>empty</em>}>{(item, i) => { if (item() === 'boom') throw new Error(`row ${i}`); return <i>{item()}</i>; }}</Index></p>);
    l4.set(['ok', 'boom']); expect(() => flush()).toThrow('row 1');
    l4.set(['ok']); flush(); expect([text(r4.container), r4.container.querySelector('em'), r4.container.querySelector('i')?.textContent]).toEqual(['ok', null, 'ok']);

    const dList = deep(['a']), rd = env.mount(() => <div><ul><For each={dList}>{(x) => <li>{x()}</li>}</For></ul><ol><Index each={dList}>{(x) => <li>{x()}</li>}</Index></ol></div>);
    const ul = rd.container.querySelector('ul')!, ol = rd.container.querySelector('ol')!;
    dList.push('b'); flush(); expect([text(ul), text(ol)]).toEqual(['ab', 'ab']);
    dList[0] = 'c'; flush(); expect([text(ul), text(ol)]).toEqual(['cb', 'cb']);
    dList.splice(0, 1); flush(); expect([text(ul), text(ol)]).toEqual(['b', 'b']);

    const keyed = deep([{ id: 1, name: 'a' }]), made = vi.fn();
    const rk = env.mount(() => <ul><For each={keyed} key={(r) => r.id}>{(r) => (made(), <li>{r().name}</li>)}</For></ul>);
    keyed[0]!.id = 2; flush(); expect([made.mock.calls.length, text(rk.container)]).toEqual([2, 'a']);

    // Single-node outro stays intact across consecutive text and element updates until done().
    const mode = signal<'outro' | 'text1' | 'text2' | 'elem1' | 'elem2'>('outro');
    let finishOutro: (() => void) | undefined;
    const leaveSpy = vi.fn((done: () => void) => { finishOutro = done; });
    const host = document.createElement('div');
    env.root(() => insert(host, () => {
      const m = mode.get();
      if (m === 'outro') { const el = Object.assign(document.createElement('p'), { textContent: 'leaving' }); setLeave(el, leaveSpy); return el; }
      if (m === 'text1') return 'first';
      if (m === 'text2') return 'second';
      return Object.assign(document.createElement(m === 'elem1' ? 'em' : 'strong'), { textContent: m === 'elem1' ? 'first-el' : 'second-el' });
    }));
    flush();
    mode.set('text1'); flush(); expect([leaveSpy.mock.calls.length, host.querySelector('p') !== null, host.textContent]).toEqual([1, true, expect.stringContaining('first')]);
    mode.set('text2'); flush(); expect(host.querySelector('p')).not.toBeNull(); expect(host.textContent).toContain('second'); expect(host.textContent).not.toContain('first');
    finishOutro!(); expect([host.querySelector('p'), host.textContent]).toEqual([null, 'second']);
    finishOutro = undefined;
    mode.set('outro'); flush(); mode.set('elem1'); flush();
    expect([leaveSpy.mock.calls.length, host.querySelector('em')?.textContent, host.querySelector('p') !== null]).toEqual([2, 'first-el', true]);
    mode.set('elem2'); flush(); expect([host.querySelector('p') !== null, host.querySelector('em'), host.querySelector('strong')?.textContent]).toEqual([true, null, 'second-el']);
    finishOutro!(); expect([host.querySelector('p'), host.innerHTML]).toEqual([null, '<strong>second-el</strong>']);
  });

  it('Portal mounts/moves/cleans up on throw, self-disposal, outro unmount, and detached start/end markers', async () => {
    const m1 = env.bodyDiv('before '), shown = signal(true), label = signal('one');
    const r1 = env.mount(() => <Show when={shown.get()}><Portal mount={m1}><b>{label.get()}</b><i>{label.get()}</i></Portal></Show>);
    m1.append(' after'); expect(m1.textContent).toBe('before oneone after');
    label.set('two'); flush(); expect(m1.textContent).toBe('before twotwo after');
    shown.set(false); flush(); expect(m1.textContent).toBe('before  after');
    shown.set(true); flush(); expect(m1.textContent).toBe('before  aftertwotwo');
    r1.unmount(); expect(m1.textContent).toBe('before  after');

    const t1 = env.bodyDiv(), t2 = env.bodyDiv(), target = signal<Node>(t1);
    const r2 = env.mount(() => <Portal mount={target.get()}><b>moved</b></Portal>);
    expect([t1.textContent, t2.textContent]).toEqual(['moved', '']);
    target.set(t2); flush(); expect([t1.childNodes.length, t2.textContent]).toEqual([0, 'moved']);
    r2.unmount(); expect(t2.childNodes).toHaveLength(0);

    const mErr = env.bodyDiv('stay'), cleaned = vi.fn();
    const Good = () => (onCleanup(cleaned), <b>partial</b>), Bad = () => { throw new Error('portal boom'); };
    expect(() => env.mount(() => <Portal mount={mErr}><Good /><Bad /></Portal>)).toThrow('portal boom');
    expect([cleaned.mock.calls.length, mErr.childNodes.length, mErr.textContent]).toEqual([1, 1, 'stay']);

    const mSelf = env.bodyDiv();
    let disposeRoot!: () => void;
    expect(() => createRoot((d) => {
      disposeRoot = d;
      const killer = () => (disposeRoot(), Object.assign(document.createElement('span'), { className: 'leaked' }));
      Portal({ mount: mSelf, children: [document.createElement('i'), killer] as unknown as JSX.Element });
    })).not.toThrow();
    expect([mSelf.querySelector('.leaked'), mSelf.childNodes.length]).toEqual([null, 0]);

    const open = signal(true), SelfDisposing = () => (effect(() => open.set(false)), <div class="ephemeral">gone</div>);
    env.mount(() => <Show when={open.get()}>{() => <Portal mount={mSelf}><SelfDisposing /></Portal>}</Show>);
    expect(() => flush()).not.toThrow();
    expect([mSelf.querySelector('.ephemeral'), mSelf.childNodes.length]).toEqual([null, 0]);

    const slow = () => ({ duration: 50, css: (t: number) => `opacity: ${t}` });
    const m0 = env.bodyDiv('keep'), s0 = signal(true);
    const r0 = env.mount(() => <Portal mount={m0}><Show when={s0.get()}><b out:slow={{}}>leaving</b></Show></Portal>);
    s0.set(false); flush(); expect(m0.querySelector('b')).not.toBeNull();
    r0.unmount(); expect([m0.querySelector('b'), m0.textContent]).toEqual([null, 'keep']);
    await new Promise((r) => setTimeout(r, 80)); expect(m0.textContent).toBe('keep');

    const md1 = env.bodyDiv('before '), sd1 = signal(true);
    const rd1 = env.mount(() => <Portal mount={md1}><Show when={sd1.get()}><b out:slow={{}}>leaving</b></Show><i>live</i></Portal>);
    md1.append(' after'); sd1.set(false); flush(); expect(md1.querySelector('b')).not.toBeNull();
    md1.childNodes[1]!.remove(); rd1.unmount();
    expect([md1.querySelector('b'), md1.querySelector('i'), [...md1.childNodes].filter((n) => n.nodeType === 8).length, md1.textContent]).toEqual([null, null, 0, 'before  after']);

    const md2 = env.bodyDiv('before '), rd2 = env.mount(() => <Portal mount={md2}><b>owned</b></Portal>);
    const sibling = md2.appendChild(Object.assign(document.createElement('span'), { textContent: 'keep-me' }));
    sibling.previousSibling!.remove(); rd2.unmount();
    expect(md2.querySelector('b')).toBeNull(); expect(md2.querySelector('span')).toBe(sibling);
    expect([[...md2.childNodes].filter((n) => n.nodeType === 8).length, md2.textContent]).toEqual([0, 'before keep-me']);
  });
});
