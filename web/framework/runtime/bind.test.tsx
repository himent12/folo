// @vitest-environment happy-dom
import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import { describe, expect, it, vi } from 'vitest';
import { bindable, defaults, effect, fade, flush, fly, For, Key, onWindow, Show, signal, splitProps, type Action, type Signal } from 'fw';
import { bindValue } from './bind';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('bind:', () => {
  it('bind:value on text/number inputs is two-way and skips redundant DOM writes for equivalent values', () => {
    const text = signal('a');
    const n = signal<number | null>(3);
    const { container } = env.mount(() => (
      <div>
        <input bind:value={text} />
        <input type="number" bind:value={n} />
      </div>
    ));
    const [t, num] = [...container.querySelectorAll('input')];
    expect(t!.value).toBe('a');
    t!.value = 'abc';
    t!.dispatchEvent(new Event('input', { bubbles: true }));
    expect(text.get()).toBe('abc');
    text.set('x');
    flush();
    expect(t!.value).toBe('x');
    num!.value = '7';
    num!.dispatchEvent(new Event('input', { bubbles: true }));
    expect(n.get()).toBe(7);

    // Equivalent non-string or null -> undefined must not rewrite input.value.
    const val = signal<unknown>(42);
    const input = document.createElement('input');
    input.type = 'text';
    input.value = '42';
    const writes = env.spyPropWrites(input, 'value', HTMLInputElement.prototype);
    env.mount(() => (bindValue(input, val), input));
    flush();
    expect(writes).toHaveLength(0);
    val.set(null);
    flush();
    expect(input.value).toBe('');
    expect(writes).toHaveLength(1);
    val.set(undefined);
    flush();
    expect(writes).toHaveLength(1);
  });

  it('bind:checked, bind:group, bind:value on select, and ref', () => {
    const on = signal(false);
    const pick = signal('b');
    const many = signal<string[]>(['x']);
    const selVal = signal('two');
    const elRef = signal<HTMLElement>();
    const show = signal(true);
    let fnRef: HTMLElement | undefined;

    const { container } = env.mount(() => (
      <div ref={(e) => (fnRef = e)}>
        <input type="checkbox" bind:checked={on} />
        <input type="radio" value="a" bind:group={pick} />
        <input type="radio" value="b" bind:group={pick} />
        <input type="checkbox" value="x" bind:group={many} />
        <input type="checkbox" value="y" bind:group={many} />
        <select bind:value={selVal}>
          <For each={['one', 'two', 'three']}>{(o) => <option value={o()}>{o()}</option>}</For>
        </select>
        <Show when={show.get()}><span ref={elRef} /></Show>
      </div>
    ));
    flush();

    const inputs = [...container.querySelectorAll('input')];
    inputs[0]!.click();
    expect(on.get()).toBe(true);
    expect(inputs[2]!.checked).toBe(true);
    inputs[1]!.click();
    expect(pick.get()).toBe('a');
    inputs[4]!.click();
    expect(many.get()).toEqual(['x', 'y']);
    many.set([]);
    flush();
    expect(inputs[3]!.checked).toBe(false);

    const sel = container.querySelector('select')!;
    expect(sel.value).toBe('two');
    sel.value = 'three';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect(selVal.get()).toBe('three');

    expect(fnRef?.tagName).toBe('DIV');
    expect(elRef.get()?.tagName).toBe('SPAN');
    show.set(false);
    flush();
    expect(elRef.get()).toBeUndefined();
  });
});

describe('bind:clientWidth', () => {
  // stress x4-soak-3: shared ResizeObserver callback must not retain unmounted elements.
  it('keeps no element alive once it has left the page, and still serves the elements after it', async () => {
    setFlagsFromString('--expose-gc');
    const gc = runInNewContext('gc') as () => void;
    let notify: ResizeObserverCallback | undefined;
    class FakeObserver {
      constructor(cb: ResizeObserverCallback) { notify ??= cb; }
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    vi.stubGlobal('ResizeObserver', FakeObserver);
    env.defer(() => vi.unstubAllGlobals());

    const width = signal(0);
    const first = env.mount(() => <div class="first" bind:clientWidth={width} />);
    flush();
    const gone = new WeakRef(first.container.firstElementChild!);
    first.unmount();

    const w2 = signal(0);
    const second = env.mount(() => <div class="second" bind:clientWidth={w2} />);
    flush();
    const el = second.container.querySelector('.second')!;
    Object.defineProperty(el, 'clientWidth', { value: 321 });
    notify!([{ target: el } as ResizeObserverEntry], {} as ResizeObserver);
    expect(w2.get()).toBe(321);
    second.unmount();
    await new Promise((r) => setTimeout(r, 0));
    gc();
    expect(gone.deref()).toBeUndefined();
  });
});

describe('props, use: & window listeners', () => {
  it('supports defaults, bindable (bound and unbound), and reactive rest spreads', () => {
    const size = signal<string | undefined>(undefined);
    const seen: string[] = [];
    const DefC = (props: { size?: string }) => {
      const p = defaults(props, { size: 'md' });
      effect(() => void seen.push(p.size));
      return null;
    };
    env.mount(() => <DefC size={size.get()} />);
    flush();
    size.set('lg');
    flush();
    size.set(undefined);
    flush();
    expect(seen).toEqual(['md', 'lg', 'md']);

    const parent = signal(1);
    let inner!: Signal<number>;
    const BindC = (props: { value?: number }) => ((inner = bindable(props, 'value', 0)), null);
    env.mount(() => <BindC bind:value={parent} />).unmount();
    // Re-mount bound and test write propagation, then unbound local override until parent changes.
    const a = env.mount(() => <BindC bind:value={parent} />);
    inner.set(5);
    expect(parent.get()).toBe(5);
    a.unmount();
    env.mount(() => <BindC value={parent.get()} />);
    inner.set(9);
    expect(inner.get()).toBe(9);
    expect(parent.get()).toBe(5);
    parent.set(6);
    expect(inner.get()).toBe(6);

    const title = signal('a');
    const Inner = (props: { title?: string }) => <i title={props.title} />;
    const Outer = (props: { label: string; title?: string }) => {
      const [, rest] = splitProps(props, ['label']);
      return <div {...rest}><Inner {...rest} /></div>;
    };
    const { container } = env.mount(() => <Outer label="x" title={title.get()} />);
    title.set('b');
    flush();
    expect(container.querySelector('div')!.title).toBe('b');
    expect(container.querySelector('i')!.title).toBe('b');
    expect(container.querySelector('div')!.hasAttribute('label')).toBe(false);
  });

  it('runs use: actions after mount with updates/destroy, supports use={[action, param]} lists, and cleans up onWindow', () => {
    const log: string[] = [];
    const action: Action<HTMLElement, string> = (node, p) => {
      log.push(`init ${p} ${node.isConnected}`);
      return { update: (q) => log.push(`update ${q}`), destroy: () => log.push('destroy') };
    };
    const p = signal('a');
    const show = signal(true);
    env.mount(() => <Show when={show.get()}>{() => <b use:action={p.get()} />}</Show>);
    expect(log).toEqual([]);
    flush();
    expect(log).toEqual(['init a true']);
    p.set('b');
    flush();
    show.set(false);
    flush();
    expect(log).toEqual(['init a true', 'update b', 'destroy']);

    const seen: string[] = [];
    const a: Action<HTMLElement, string> = (_, v) => void seen.push(`a ${v}`);
    const b: Action<HTMLElement> = () => void seen.push('b');
    env.mount(() => (
      <div>
        <i use={[a, 'x']} />
        <i use={[[a, 'y'], b]} />
      </div>
    ));
    flush();
    expect(seen).toEqual(['a x', 'a y', 'b']);

    const fn = vi.fn();
    const WinC = () => (onWindow('keydown', fn), null);
    const w = env.mount(() => <WinC />);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' }));
    w.unmount();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'a' }));
    expect(fn).toHaveBeenCalledOnce();
  });
});

describe('transitions', () => {
  it('keeps removing For rows until outro ends, plays intros only after mount, and plays Key re-creation intros', async () => {
    const list = signal([1, 2]);
    const ends: string[] = [];
    const slow = (node: Element) => {
      node.addEventListener('outroend', () => ends.push('out'));
      node.addEventListener('introend', () => ends.push('in'));
      return { duration: 10, css: (t: number) => `opacity: ${t}` };
    };
    const { container } = env.mount(() => (
      <ul><For each={list.get()}>{(n) => <li transition:slow={{}}>{n()}</li>}</For></ul>
    ));
    flush();
    await new Promise((r) => setTimeout(r, 80));
    expect(ends).toEqual([]);
    list.set([1, 2, 3]);
    flush();
    await vi.waitFor(() => expect(ends).toEqual(['in']), { timeout: 3000, interval: 10 });
    list.set([1, 3]);
    flush();
    expect(container.querySelectorAll('li')).toHaveLength(3);
    await vi.waitFor(() => expect(ends).toEqual(['in', 'out']), { timeout: 3000, interval: 10 });
    expect(container.textContent).toBe('13');

    const k = signal(1);
    const keyEnds: number[] = [];
    const t = (node: Element) => {
      node.addEventListener('introend', () => keyEnds.push(k.peek()));
      return { duration: 10, css: (x: number) => `opacity: ${x}` };
    };
    env.mount(() => <Key when={k.get()}><div in:t={{}}>{k.get()}</div></Key>);
    flush();
    await new Promise((r) => setTimeout(r, 60));
    expect(keyEnds).toEqual([]);
    k.set(2);
    flush();
    await vi.waitFor(() => expect(keyEnds).toEqual([2]), { timeout: 3000, interval: 10 });
  });

  it('fade and fly produce Svelte’s css', () => {
    const el = env.bodyDiv();
    el.style.opacity = '1';
    expect(fade(el, { duration: 160 }).css!(0.5, 0.5)).toBe('opacity: 0.5');
    const f = fly(el, { y: 8 });
    expect(f.css!(0.5, 0.5).replace(/\s+/g, ' ').trim()).toBe('transform: translate(0px, 4px); opacity: 0.5');
    expect(f.duration).toBe(400);
  });
});
