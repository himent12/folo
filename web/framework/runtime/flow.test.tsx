// @vitest-environment happy-dom
// Control flow test suite: Show, Switch/Match, Key, Dynamic, For, Index, Portal, focus, duplicates, error recovery, and outros.
import { describe, expect, it, vi } from 'vitest';
import { createRoot, Dynamic, For, Index, Key, Match, Portal, Show, Switch, deep, effect, flush, onCleanup, onMount, signal } from 'fw';
import { transition } from 'fw/internal';
import { insert, setLeave } from './dom';
import { expectSameNodes, useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const text = (el: Element) => el.textContent;

describe('Show, Switch, Key, Dynamic & conditionals', () => {
  it('handles Show (keyed & unkeyed), Switch/Match, Key, JSX conditionals/&&, Dynamic refs, reactive fallbacks, and transition throws', () => {
    const v = signal<number | null>(1), created = vi.fn(), disposed = vi.fn();
    const Inner = (p: { v: () => number }) => (created(), onCleanup(disposed), <b>{p.v()}</b>);
    const r1 = env.mount(() => <div><Show when={v.get()} fallback={<i>none</i>}>{(n) => <Inner v={n} />}</Show></div>);
    const b = r1.container.querySelector('b');
    v.set(2); flush(); expect([text(r1.container), created.mock.calls.length, r1.container.querySelector('b')]).toEqual(['2', 1, b]);
    v.set(null); flush(); expect([text(r1.container), disposed.mock.calls.length]).toEqual(['none', 1]);

    const kv = signal('a'), r2 = env.mount(() => <Show when={kv.get()} keyed>{(x) => <b>{x()}</b>}</Show>);
    const kb = r2.container.querySelector('b');
    kv.set('b'); flush(); expect(text(r2.container)).toBe('b'); expect(r2.container.querySelector('b')).not.toBe(kb);

    const n = signal(1), made = vi.fn(), Big = () => (made(), <b>big</b>);
    const r4 = env.mount(() => <div>{n.get() > 5 ? <Big /> : n.get() > 2 ? 'mid' : <i>{n.get()}</i>}</div>);
    n.set(3); flush(); expect(text(r4.container)).toBe('mid');
    n.set(6); flush(); n.set(7); flush(); expect(made).toHaveBeenCalledTimes(1);

    const outer = signal(true), count = signal(1), staticZero = 0;
    let childMounts = 0;
    const Child = () => (childMounts++, <span class="child">ok</span>);
    const r5 = env.mount(() => (
      <div>
        <section class="t">{outer.get() && (count.get() ? <Child /> : <em class="alt">no</em>)}</section>
        <section class="z">{staticZero && <u>nope</u>}</section>
      </div>
    ));
    flush(); const firstChild = r5.container.querySelector('.child');
    count.set(2); flush(); expect([r5.container.querySelector('.child'), childMounts, r5.container.querySelector('.z')?.textContent]).toEqual([firstChild, 1, '']);
    count.set(0); flush(); expect(r5.container.querySelector('.t')?.textContent).toBe('no');

    const sw = signal(1);
    const rSw = env.mount(() => <Switch fallback={<i>other</i>}><Match when={sw.get() === 1}>one</Match><Match when={sw.get() === 2}>two</Match></Switch>);
    expect(text(rSw.container)).toBe('one');
    sw.set(2); flush(); expect(text(rSw.container)).toBe('two');
    sw.set(3); flush(); expect(text(rSw.container)).toBe('other');

    const k = signal('a'), other = signal(0), kMade = vi.fn(), KC = () => (kMade(), <b>{other.get()}</b>);
    env.mount(() => <Key when={k.get()}>{() => <KC />}</Key>);
    other.set(1); flush(); expect(kMade).toHaveBeenCalledTimes(1);
    k.set('b'); flush(); expect(kMade).toHaveBeenCalledTimes(2);

    const tag = signal<'button' | 'a'>('button'), elRef = signal<Element | undefined>(undefined);
    const rDyn = env.mount(() => <Dynamic component={tag.get()} ref={elRef}>go</Dynamic>);
    flush(); expect(elRef.peek()?.tagName).toBe('BUTTON');
    tag.set('a'); flush(); expect(elRef.peek()?.tagName).toBe('A');
    rDyn.unmount(); expect(elRef.peek()).toBeUndefined();

    const ok = signal(false), msg = signal('loading'), items = signal<string[]>([]), emptyText = signal('empty');
    const rFb = env.mount(() => (
      <div>
        <section class="s"><Show when={ok.get()} fallback={msg.get()}>{() => <span>main</span>}</Show></section>
        <section class="f"><For each={items.get()} key={(x) => x} fallback={emptyText.get()}>{(x) => <span>{x()}</span>}</For></section>
        <section class="i"><Index each={items.get()} fallback={emptyText.get()}>{(x) => <span>{x()}</span>}</Index></section>
      </div>
    ));
    flush(); msg.set('still'); emptyText.set('zero'); flush();
    expect(['.s', '.f', '.i'].map((s) => rFb.container.querySelector(s)?.textContent)).toEqual(['still', 'zero', 'zero']);
    ok.set(true); items.set(['one']); flush();
    expect(['.s', '.f', '.i'].map((s) => rFb.container.querySelector(s)?.textContent)).toEqual(['main', 'one', 'one']);

    // Show clears prior branch transitions before throwing so recovery does not double-run outros.
    const tMode = signal<'a' | 'throw' | 'b'>('a');
    let leaveCalls = 0;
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
    flush(); tMode.set('throw'); expect(() => flush()).toThrow('branch-boom');
    tMode.set('b'); flush(); expect([leaveCalls, text(rTr.container)]).toEqual([1, 'b']);
  });
});

describe('For', () => {
  const mk = (id: number, label = `L${id}`) => ({ id, label });
  const setup = (initial: { id: number; label: string }[]) => {
    const list = signal(initial);
    const r = env.mount(() => <ul><For each={list.get()} key={(x) => x.id} fallback={<li>empty</li>}>{(item, i) => <li>{i()}:{item().label}</li>}</For></ul>);
    return { list, ...r, ul: r.container.querySelector('ul')!, lis: () => [...r.container.querySelectorAll('li')] };
  };

  it('reuses nodes by key, fast-paths swaps/rotates/replaces/in-place updates, and passes random reorders', () => {
    const items = [1, 2, 3, 4, 5].map((id) => mk(id)), s0 = setup(items), before = s0.lis();
    s0.list.set([items[4]!, items[1]!, items[2]!, items[3]!, items[0]!]); flush();
    expectSameNodes(s0.lis(), [before[4]!, before[1]!, before[2]!, before[3]!, before[0]!]);
    s0.list.set([{ id: 5, label: 'five' }, ...s0.list.peek().slice(1)]); flush();
    expect([s0.lis()[0], s0.lis()[0]!.textContent]).toEqual([before[4], '0:five']);
    s0.list.set([]); flush(); expect(text(s0.container)).toBe('empty');
    s0.list.set(items.slice(0, 2)); flush(); expect(text(s0.container)).toBe('0:L11:L2');

    const items20 = Array.from({ length: 20 }, (_, i) => mk(i, String(i))), s20 = setup(items20);
    const spy = env.spyOn(s20.ul, 'insertBefore'), next = items20.slice();
    [next[1], next[18]] = [next[18]!, next[1]!];
    s20.list.set(next); flush();
    expect(spy).toHaveBeenCalledTimes(2);

    const items30 = Array.from({ length: 30 }, (_, i) => mk(i, String(i))), s30 = setup(items30);
    let seed = 7;
    const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    for (let round = 0; round < 15; round++) {
      const n = items30.filter(() => rand() > 0.3).sort(() => rand() - 0.5);
      s30.list.set(n); flush();
      expect(s30.lis().map((li) => li.textContent)).toEqual(n.map((x, i) => `${i}:${x.label}`));
    }

    const sf = setup([mk(1), mk(2), mk(3), mk(4), mk(5)]), fIns = env.spyOn(sf.ul, 'insertBefore'), fRep = env.spyOn(sf.ul, 'replaceChild');
    const bSwap = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bSwap[0]!, bSwap[2]!, bSwap[1]!, bSwap[3]!, bSwap[4]!]);
    fIns.mockClear(); const bRotR = sf.lis(); sf.list.set([mk(1), mk(4), mk(3), mk(2), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotR[0]!, bRotR[3]!, bRotR[1]!, bRotR[2]!, bRotR[4]!]);
    fIns.mockClear(); const bRotL = sf.lis(); sf.list.set([mk(1), mk(3), mk(2), mk(4), mk(5)]); flush();
    expect(fIns).toHaveBeenCalledTimes(1); expectSameNodes(sf.lis(), [bRotL[0]!, bRotL[2]!, bRotL[3]!, bRotL[1]!, bRotL[4]!]);
    fRep.mockClear(); const bRep = sf.lis(); sf.list.set([mk(1), mk(3), mk(99), mk(4), mk(5)]); flush();
    expect([fRep.mock.calls.length, sf.lis()[0] === bRep[0], sf.lis()[2] !== bRep[2], sf.lis()[2]!.textContent]).toEqual([1, true, true, '2:L99']);
  });

  it('preserves focus across moves with single parent check, handles FIFO duplicate keys and SameValueZero NaN/-0/+0', () => {
    const list = signal([1, 2, 3, 4, 5]);
    const r = env.mount(() => <section><button id="outside">out</button><ul><For each={list.get()}>{(n) => <li><input value={String(n())} /></li>}</For></ul></section>);
    const outside = r.container.querySelector<HTMLButtonElement>('#outside')!, ul = r.container.querySelector('ul')!;
    const rowSpies = [...ul.querySelectorAll('li')].map((li) => env.spyOn(li, 'contains')), parentSpy = env.spyOn(ul, 'contains');
    outside.focus(); list.set([5, 3, 1, 4, 2]); flush();
    expect([parentSpy.mock.calls.length, document.activeElement]).toEqual([1, outside]);
    for (const s of rowSpies) expect(s).not.toHaveBeenCalled();

    const target = ul.querySelectorAll('input')[0]!; target.focus();
    list.set([4, 2, 5, 1, 3]); flush(); expect(document.activeElement).toBe(target);
    const doomed = ul.querySelectorAll('input')[0]!; doomed.focus(); list.set([3, 1, 5, 2]); flush(); expect(document.activeElement).not.toBe(doomed);

    const dup = signal(['a', 'x', 'a', 'b', 'y', 'a']);
    const rd = env.mount(() => <p><For each={dup.get()}>{(x) => <i>{x()}</i>}</For></p>);
    const b1 = [...rd.container.querySelectorAll('i')];
    dup.set(['a', 'b', 'a', 'x', 'a', 'y']); flush();
    expectSameNodes([...rd.container.querySelectorAll('i')], [b1[0]!, b1[3]!, b1[2]!, b1[1]!, b1[5]!, b1[4]!]);

    const svz = signal([{ k: Number.NaN, label: 'n0' }, { k: -0, label: 'z0' }, { k: 1, label: 'o0' }]);
    let created = 0;
    const rSvz = env.mount(() => <ul><For each={svz.get()} key={(x) => x.k}>{(item) => (created++, <li>{item().label}</li>)}</For></ul>);
    flush(); const [liNan, liZero, liOne] = [...rSvz.container.querySelectorAll('li')];
    svz.set([{ k: 1, label: 'o1' }, { k: +0, label: 'z1' }, { k: Number.NaN, label: 'n1' }]); flush();
    expectSameNodes([...rSvz.container.querySelectorAll('li')], [liOne!, liZero!, liNan!]);
    expect([created, text(rSvz.container)]).toEqual([3, 'o1z1n1']);
  });

  it('disposes rows cleanly, supports function items, and recovers from row/fallback/cleanup throws', () => {
    const f1 = vi.fn(() => 'one'), f2 = vi.fn(() => 'two'), fnList = signal<Array<() => string>>([f1]);
    const rFn = env.mount(() => <p><For each={fnList.get()} key={(_, i) => i}>{(fn) => <i>{fn()()}</i>}</For></p>);
    fnList.set([f2]); flush(); expect([text(rFn.container), f1.mock.calls.length, f2.mock.calls.length]).toEqual(['two', 1, 1]);

    const rows = signal([1, 2]), showInner = signal(true), outSpy = vi.fn(), fastOut = () => (outSpy(), { duration: 0 });
    const rOut = env.mount(() => <ul><For each={rows.get()}>{(id) => <li><Show when={showInner.get()}><span out:fastOut={{}}>{id()}</span></Show></li>}</For></ul>);
    showInner.set(false); flush(); rows.set([1]); flush();
    expect([outSpy.mock.calls.length, rOut.container.querySelectorAll('li').length]).toEqual([2, 1]);

    const mounted: string[] = [], disp: string[] = [], list = signal(['a']);
    const va = env.mount(() => <div><For each={list.get()} key={(x) => x}>{(item) => { const v = item(); onMount(() => void mounted.push(v)); onCleanup(() => void disp.push(v)); if (v === 'bad') throw new Error('row-boom'); return <span>{v}</span>; }}</For></div>);
    flush(); list.set(['a', 'x', 'bad']); expect(() => flush()).toThrow('row-boom');
    expect([disp, mounted]).toEqual([['bad', 'x'], ['a']]);
    list.set(['a', 'ok']); flush(); expect([text(va.container), mounted]).toEqual(['aok', ['a', 'ok']]);

    const cleaned: string[] = [];
    let failClean = 'a';
    const cItems = signal(['a', 'b', 'c']);
    const vc = env.mount(() => <div><For each={cItems.get()} key={(x) => x}>{(item) => { const v = item(); onCleanup(() => { cleaned.push(v); if (v === failClean) { failClean = ''; throw new Error(`boom:${v}`); } }); return <span>{v}</span>; }}</For></div>);
    flush(); cItems.set([]); expect(() => flush()).toThrow('boom:a'); expect([cleaned, text(vc.container)]).toEqual([['a', 'b', 'c'], '']);
    cItems.set(['x', 'y']); flush(); expect(text(vc.container)).toBe('xy');
  });
});

describe('Index, deep() arrays, single-node outros & Portal', () => {
  it('Index reuses slots/caches empty refs/recovers on throw, tracks deep() arrays, and holds single-node outros', () => {
    const l1 = signal(['a', 'b']), r1 = env.mount(() => <p><Index each={l1.get()} fallback={<em>empty</em>}>{(x, i) => <i>{i}{x()}</i>}</Index></p>);
    const first = r1.container.querySelector('i');
    l1.set(['z', 'b', 'c']); flush(); expect([text(r1.container), r1.container.querySelector('i')]).toEqual(['0z1b2c', first]);
    l1.set([]); flush(); expect(text(r1.container)).toBe('empty');

    const l3 = signal<string[] | undefined>([]), reader = Index({ get each() { return l3.get(); }, fallback: 'empty', children: (item) => item }) as () => unknown[];
    const seen = env.watch(() => reader()), emptyArr = reader();
    l3.set([]); flush(); l3.set(undefined); flush(); expect([reader(), seen.length]).toEqual([emptyArr, 1]);
    l3.set(['a', 'b']); flush(); const twoArr = reader(); l3.set(['x', 'y']); flush(); expect([reader(), seen.length]).toEqual([twoArr, 2]);

    const l4 = signal<string[]>([]), r4 = env.mount(() => <p><Index each={l4.get()} fallback={<em>empty</em>}>{(item, i) => { if (item() === 'boom') throw new Error(`row ${i}`); return <i>{item()}</i>; }}</Index></p>);
    l4.set(['ok', 'boom']); expect(() => flush()).toThrow('row 1');
    l4.set(['ok']); flush(); expect(text(r4.container)).toBe('ok');

    const dList = deep(['a']), rd = env.mount(() => <div><ul><For each={dList}>{(x) => <li>{x()}</li>}</For></ul><ol><Index each={dList}>{(x) => <li>{x()}</li>}</Index></ol></div>);
    dList.push('b'); flush(); dList[0] = 'c'; flush(); dList.splice(0, 1); flush();
    expect([text(rd.container.querySelector('ul')!), text(rd.container.querySelector('ol')!)]).toEqual(['b', 'b']);

    const mode = signal<'outro' | 'text1' | 'text2' | 'elem'>('outro');
    let finishOutro: (() => void) | undefined;
    const leaveSpy = vi.fn((done: () => void) => { finishOutro = done; });
    const host = document.createElement('div');
    env.root(() => insert(host, () => {
      const m = mode.get();
      if (m === 'outro') { const el = Object.assign(document.createElement('p'), { textContent: 'leaving' }); setLeave(el, leaveSpy); return el; }
      return m === 'elem' ? Object.assign(document.createElement('strong'), { textContent: 'el' }) : m;
    }));
    flush(); mode.set('text1'); flush(); mode.set('text2'); flush();
    expect([leaveSpy.mock.calls.length, host.querySelector('p') !== null, host.textContent]).toEqual([1, true, 'leavingtext2']);
    finishOutro!(); expect([host.querySelector('p'), host.textContent]).toEqual([null, 'text2']);
  });

  it('Portal mounts, retargets, cleans up on throw/self-disposal/outro unmount, and survives detached markers', async () => {
    const m1 = env.bodyDiv('before '), t2 = env.bodyDiv(), target = signal<Node>(m1), shown = signal(true), label = signal('one');
    const r = env.mount(() => <Show when={shown.get()}><Portal mount={target.get()}><b>{label.get()}</b></Portal></Show>);
    m1.append(' after'); expect(m1.textContent).toBe('before one after');
    label.set('two'); flush(); expect(m1.textContent).toBe('before two after');
    target.set(t2); flush(); expect([m1.textContent, t2.textContent]).toEqual(['before  after', 'two']);
    shown.set(false); flush(); expect(t2.childNodes).toHaveLength(0);
    r.unmount();

    const mErr = env.bodyDiv('stay'), cleaned = vi.fn();
    const Good = () => (onCleanup(cleaned), <b>partial</b>), Bad = () => { throw new Error('portal boom'); };
    expect(() => env.mount(() => <Portal mount={mErr}><Good /><Bad /></Portal>)).toThrow('portal boom');
    expect([cleaned.mock.calls.length, mErr.textContent]).toEqual([1, 'stay']);

    const mSelf = env.bodyDiv();
    let disposeRoot!: () => void;
    createRoot((d) => {
      disposeRoot = d;
      Portal({ mount: mSelf, children: [document.createElement('i'), () => (disposeRoot(), document.createElement('span'))] as unknown as JSX.Element });
    });
    expect(mSelf.childNodes).toHaveLength(0);

    const slow = () => ({ duration: 50, css: (t: number) => `opacity: ${t}` });
    const md = env.bodyDiv('before '), sd = signal(true);
    const rd = env.mount(() => <Portal mount={md}><Show when={sd.get()}><b out:slow={{}}>leaving</b></Show><i>live</i></Portal>);
    md.append(' after'); sd.set(false); flush(); expect(md.querySelector('b')).not.toBeNull();
    md.childNodes[1]!.remove(); rd.unmount();
    expect([md.querySelector('b'), md.querySelector('i'), md.textContent]).toEqual([null, null, 'before  after']);
  });
});
