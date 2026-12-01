// @vitest-environment happy-dom
// propJsx regression tests: conditional presence-check claiming, multi-insertion distinct DOM nodes,
// callback preservation, owner/context propagation through wrappers/Dynamic, and throwing cleanup recovery.
import { describe, expect, it } from 'vitest';
import { computed, createContext, flush, onCleanup, signal } from './core';
import { defaults, mergeProps, splitProps } from './component';
import { Dynamic } from './flow';
import { useRuntimeTest } from './testHelpers.testing';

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
    onCleanup(() => {
      if (armed) {
        armed = false;
        throw new Error(msg);
      }
    });
    return <em>{text}</em>;
  };
}

describe('propJsx', () => {
  it('memoizes and disposes JSX props checked in conditionals without leaking actions or double-mounting', () => {
    const CTX = createContext('missing');
    let mounts = 0, destroys = 0, ctxSeen = '';
    const act = () => (mounts++, { destroy: () => void destroys++ });
    const Leaf = () => ((ctxSeen = CTX.get()), <em use:act>ok</em>);
    const RowBox = (props: { control?: JSX.Element; extra?: string }) => {
      CTX.set('from-row');
      return <section data-extra={props.extra}>{props.control ? <div class="ctl">{props.control}</div> : null}</section>;
    };

    const extra = signal('a');
    const v1 = env.mount(() => <RowBox {...{ extra: extra.get() }} control={<Leaf />} />);
    flush();
    expect([mounts, destroys, ctxSeen, v1.container.querySelector('.ctl em')?.textContent]).toEqual([1, 0, 'from-row', 'ok']);
    v1.unmount();
    expect(destroys).toBe(1);

    const t = makeTracked('span', 'hi');
    const open = signal(false);
    const GateBox = (props: { body?: JSX.Element }) => <div>{open.get() ? <div class="body">{props.body}</div> : null}</div>;
    const v2 = env.mount(() => <GateBox body={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([0, 0]);
    open.set(true); flush(); expect(t.tuple()).toEqual([1, 0]);
    open.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    open.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v2.unmount(); expect(t.counts.destroys).toBe(2);
  });

  it('keeps distinct DOM nodes for multi-insertion JSX props and preserves callback values in conditional props', () => {
    const Dual = (props: { slot: JSX.Element }) => <><div class="a">{props.slot}</div><div class="b">{props.slot}</div></>;
    const v1 = env.mount(() => <Dual slot={<em>slot</em>} />);
    flush();
    expect([v1.container.querySelector('.a em')?.textContent, v1.container.querySelector('.b em')?.textContent]).toEqual(['slot', 'slot']);

    const DualCond = (props: { slot?: JSX.Element }) => <>{props.slot ? <><div class="a">{props.slot}</div><div class="b">{props.slot}</div></> : null}</>;
    const v2 = env.mount(() => <DualCond slot={<em>both</em>} />);
    flush();
    expect([v2.container.querySelector('.a em')?.textContent, v2.container.querySelector('.b em')?.textContent]).toEqual(['both', 'both']);

    const show = signal(false);
    const seen: boolean[] = [];
    const cb = (arg: { ok: boolean }) => (seen.push(arg.ok), <span>{arg.ok ? 'yes' : 'no'}</span>);
    const Consumer = (props: { slot: JSX.Element | ((arg: { ok: boolean }) => JSX.Element) }) => (
      <div>{typeof props.slot === 'function' ? props.slot({ ok: true }) : props.slot}</div>
    );
    const v3 = env.mount(() => <Consumer slot={show.get() ? <em>elem</em> : cb} />);
    flush();
    expect([seen, v3.container.textContent]).toEqual([[true], 'yes']);
    show.set(true); flush();
    expect(v3.container.querySelector('em')?.textContent).toBe('elem');
  });

  it('updates reactive propJsx once without double-mounting and propagates owner/context through Dynamic, splitProps, and defaults', () => {
    const mounts: string[] = [], destroys: string[] = [];
    const Tag = (props: { name: string }) => (mounts.push(props.name), onCleanup(() => destroys.push(props.name)), <b>{props.name}</b>);

    const flag = signal(false), open = signal(true);
    const Card = (props: { body: JSX.Element }) => <div class="card">{props.body}</div>;
    const v1 = env.mount(() => <Card body={flag.get() ? <Tag name="B" /> : <Tag name="A" />} />);
    flush(); expect([mounts, destroys]).toEqual([['A'], []]);
    flag.set(true); flush();
    expect([mounts, destroys, v1.container.textContent]).toEqual([['A', 'B'], ['A'], 'B']);
    v1.unmount(); expect(destroys).toEqual(['A', 'B']);

    mounts.length = destroys.length = 0;
    flag.set(false);
    const BareGate = (props: { body: JSX.Element }) => <div>{open.get() ? props.body : null}</div>;
    env.mount(() => <BareGate body={flag.get() ? <Tag name="B" /> : <Tag name="A" />} />);
    flush(); expect(mounts).toEqual(['A']);
    flag.set(true); flush(); expect([mounts, destroys]).toEqual([['A', 'B'], ['A']]);
    open.set(false); flush(); expect(destroys).toEqual(['A', 'B']);

    // Dynamic + splitProps + defaults preserves context, disposes on swap, and hides internal symbols.
    const CTX = createContext('missing');
    let ctxSeen = '', leafMounts = 0, leafDestroys = 0;
    const Leaf = () => ((ctxSeen = CTX.get()), leafMounts++, onCleanup(() => leafDestroys++), <i>leaf</i>);
    const RowChild = (props: { control?: JSX.Element; label?: string }) => {
      CTX.set('from-row');
      const p = defaults(props, { label: 'def' });
      const [local, rest] = splitProps(p, ['label']);
      expect(Reflect.ownKeys(mergeProps(p)).filter((k) => typeof k === 'symbol')).toEqual([]);
      expect(Reflect.ownKeys(rest).filter((k) => typeof k === 'symbol')).toEqual([]);
      return <section data-label={local.label}>{rest.control ? <div class="ctl">{rest.control}</div> : null}</section>;
    };
    const showDyn = signal(true);
    const v3 = env.mount(() => <Dynamic component={showDyn.get() ? RowChild : null} control={<Leaf />} />);
    flush(); expect([ctxSeen, leafMounts, leafDestroys]).toEqual(['from-row', 1, 0]);
    showDyn.set(false); flush(); expect(leafDestroys).toBe(1);
    showDyn.set(true); flush();
    expect([leafMounts, v3.container.querySelector('.ctl i')?.textContent]).toEqual([2, 'leaf']);
    v3.unmount(); expect(leafDestroys).toBe(2);
  });

  it('disposes hidden aliased/nested-cond JSX props, keeps distinct [props.body, props.body] nodes, and isolates multi-hop/nested forwarding', () => {
    type Slot = JSX.Element;
    const t = makeTracked('em', 'x');
    const open = signal(true);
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
    flush();
    expect(v3.container.querySelectorAll('em')).toHaveLength(2);
    expect(t.tuple()).toEqual([2, 0]);
    v3.unmount(); expect(t.counts.destroys).toBe(2);

    // Multi-hop forwarding through Dynamic + dynamic spread + splitProps + mergeProps.
    const CTX = createContext('missing');
    let seenCtx = '', mounts = 0, destroys = 0;
    const CtxLeaf = () => ((seenCtx = CTX.get()), mounts++, onCleanup(() => destroys++), <i>ok</i>);
    const InnerConsumer = (props: { control?: JSX.Element }) => {
      CTX.set('inner-ctx');
      const m = mergeProps({ extra: 'def' }, props);
      return <section>{m.control ? <div class="c">{m.control}</div> : null}</section>;
    };
    const MidForward = (props: { control?: JSX.Element; tag?: string }) => {
      CTX.set('mid-ctx');
      const [, rest] = splitProps(props, ['tag']);
      return <InnerConsumer {...rest} />;
    };
    const showDyn = signal(true), dynExtra = signal('e1');
    env.mount(() => <Dynamic {...{ extra: dynExtra.get() }} component={showDyn.get() ? MidForward : null} control={<CtxLeaf />} />);
    flush(); expect([seenCtx, mounts, destroys]).toEqual(['inner-ctx', 1, 0]);
    showDyn.set(false); flush(); expect(destroys).toBe(1);

    // Nested JSX props isolate outer/inner context and share cond memo across pass-through.
    const NEST = createContext('none');
    let deepCtx = '';
    mounts = destroys = 0;
    const Deep = () => ((deepCtx = NEST.get()), mounts++, onCleanup(() => destroys++), <u>deep</u>);
    const InnerBadge = (props: { badge?: JSX.Element }) => (NEST.set('from-inner'), <span>{props.badge ? <b>{props.badge}</b> : null}</span>);
    const PassChild = (props: { control?: JSX.Element }) => <div class="pass">{props.control}</div>;
    const OuterBox = (props: { control?: JSX.Element }) => (NEST.set('from-outer'), <article>{props.control ? <PassChild {...props} /> : null}</article>);
    const v5 = env.mount(() => <OuterBox {...{ extra: dynExtra.get() }} control={<InnerBadge badge={<Deep />} />} />);
    flush(); expect([deepCtx, mounts, destroys]).toEqual(['from-inner', 1, 0]);
    v5.unmount(); expect(destroys).toBe(1);
  });

  it('preserves sibling cleanups, recovers computeds after throwing propJsx cleanup, and handles chained/nested ternary conds', () => {
    // 1. Sibling cleanups survive _onEmpty teardown on earlier JSX prop.
    const sib = makeTracked('span', 'leaf');
    const SiblingHost = (props: { slot: JSX.Element }) => <><div>{props.slot}</div><div>{props.slot}</div><sib.Comp /></>;
    const v1 = env.mount(() => <SiblingHost slot={<sib.Comp />} />);
    flush(); expect(v1.container.querySelectorAll('span')).toHaveLength(3);
    v1.unmount(); expect(sib.counts.destroys).toBe(3);

    // 2. Direct and chained computeds recover after throwing propJsx cleanup.
    for (const chained of [false, true]) {
      const open = signal(true);
      const Flaky = makeFlaky(chained ? 'chain cleanup boom' : 'cleanup boom', chained ? 'chain' : 'flaky');
      const Host = (props: { slot: JSX.Element }) => {
        const inner = computed(() => (open.get() ? props.slot : null));
        const val = chained ? computed(() => inner.get()) : inner;
        return <div>{val.get()}</div>;
      };
      const v = env.mount(() => <Host slot={<Flaky />} />);
      flush(); expect(v.container.querySelector('em')?.textContent).toBe(chained ? 'chain' : 'flaky');
      open.set(false); expect(() => flush()).toThrow(chained ? 'chain cleanup boom' : 'cleanup boom');
      open.set(true); expect(() => flush()).not.toThrow();
      expect(v.container.querySelector('em')?.textContent).toBe(chained ? 'chain' : 'flaky');
      v.unmount();
    }

    // 3. Chained else-if and directly nested ternaries anchor conds to the enclosing owner.
    const t = makeTracked('i', 'ok');
    const a = signal(false), showBody = signal(true);
    const ElseIfHost = (props: { body?: JSX.Element }) => <div>{a.get() ? <span>A</span> : props.body ? <b>{props.body}</b> : null}</div>;
    const v3 = env.mount(() => <ElseIfHost body={showBody.get() ? <t.Comp /> : null} />);
    flush(); expect(t.tuple()).toEqual([1, 0]);
    a.set(true); flush(); expect(t.tuple()).toEqual([1, 1]);
    a.set(false); flush(); expect(t.tuple()).toEqual([2, 1]);
    showBody.set(false); flush(); expect(t.tuple()).toEqual([2, 2]);
    showBody.set(true); flush();
    expect([t.tuple(), v3.container.querySelector('b i')?.textContent]).toEqual([[3, 2], 'ok']);
    v3.unmount(); expect(t.counts.destroys).toBe(3);

    t.reset();
    const outer = signal(true);
    const DirectNested = (props: { body?: JSX.Element }) => <div>{outer.get() ? (props.body ? <b>{props.body}</b> : null) : null}</div>;
    const v4 = env.mount(() => <DirectNested body={<t.Comp />} />);
    flush(); expect(t.tuple()).toEqual([1, 0]);
    outer.set(false); flush(); expect(t.tuple()).toEqual([1, 1]);
    outer.set(true); flush(); expect(t.tuple()).toEqual([2, 1]);
    v4.unmount(); expect(t.counts.destroys).toBe(2);

    // 4. Throwing cleanup in one propJsx source does not skip sibling propJsx cleanup.
    const pairOpen = signal(true);
    let secondCleaned = 0;
    const BadFirst = () => (onCleanup(() => { throw new Error('first boom'); }), <b>first</b>);
    const GoodSecond = () => (onCleanup(() => secondCleaned++), <i>second</i>);
    const PairHost = (props: { first: JSX.Element; second: JSX.Element }) => {
      const both = computed(() => [props.first, props.second]);
      return <section>{pairOpen.get() ? <div>{both.get()}</div> : null}</section>;
    };
    const v6 = env.mount(() => <PairHost first={<BadFirst />} second={<GoodSecond />} />);
    flush();
    expect([v6.container.querySelector('b')?.textContent, v6.container.querySelector('i')?.textContent]).toEqual(['first', 'second']);
    pairOpen.set(false);
    expect(() => flush()).toThrow('first boom');
    expect(secondCleaned).toBe(1);

    // 5. Repeated reads of the same JSX prop inside a single computed produce distinct DOM nodes and clean both up.
    const rep = makeTracked('em', 'leaf');
    const RepComputed = (props: { slot: JSX.Element }) => {
      const both = computed(() => [props.slot, props.slot]);
      return <div>{both.get()}</div>;
    };
    const v7 = env.mount(() => <RepComputed slot={<rep.Comp />} />);
    flush(); expect(v7.container.querySelectorAll('em')).toHaveLength(2);
    v7.unmount(); expect(rep.counts.destroys).toBe(2);
  });
});
