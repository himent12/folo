// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { useRuntimeTest } from './testHelpers.testing';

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

describe('delegated events', () => {
  it('schedules neither setTimeout nor queueMicrotask and handles repeated/sealed dispatches cleanly', async () => {
    const timeoutSpy = env.spyOn(globalThis, 'setTimeout');
    const microtaskSpy = env.spyOn(globalThis, 'queueMicrotask');
    let calls = 0;
    const { container } = env.mount(() => <button onclick={() => calls++}>go</button>);
    const btn = container.querySelector('button')!;

    const ev = new MouseEvent('click', { bubbles: true });
    btn.dispatchEvent(ev);
    btn.dispatchEvent(ev);
    await Promise.resolve();
    btn.dispatchEvent(ev);
    expect(calls).toBe(3);

    const sealedAfter = new MouseEvent('click', { bubbles: true });
    btn.dispatchEvent(sealedAfter);
    Object.seal(sealedAfter);
    btn.dispatchEvent(ev);
    expect(calls).toBe(5);
    expect(timeoutSpy).not.toHaveBeenCalled();
    expect(microtaskSpy).not.toHaveBeenCalled();
  });

  it('handles synchronous re-dispatch on detached and sibling render roots without skipping or double-firing', () => {
    const detached = document.createElement('div');
    let detachedCalls = 0;
    env.mount(() => <button onclick={() => detachedCalls++}>detached</button>, detached);
    const ev = new MouseEvent('click', { bubbles: true });
    detached.querySelector('button')!.dispatchEvent(ev);
    detached.querySelector('button')!.dispatchEvent(ev);
    expect(detachedCalls).toBe(2);

    const root1El = env.bodyDiv();
    const root2El = env.bodyDiv();
    const cap1 = captureClickListener(root1El, HTMLElement.prototype);
    const cap2 = captureClickListener(root2El, HTMLElement.prototype);
    let c1 = 0, c2 = 0;
    try {
      env.mount(() => <button onclick={() => c1++}>one</button>, root1El);
      env.mount(() => <button onclick={() => c2++}>two</button>, root2El);
    } finally {
      cap1.restore();
      cap2.restore();
    }

    const b1 = root1El.querySelector('button')!;
    const b2 = root2El.querySelector('button')!;
    const path1 = [b1, root1El, document.body, document.documentElement, document, window];
    const path2 = [b2, root2El, document.body, document.documentElement, document, window];
    let activePath: EventTarget[] = path1;
    const reused = syntheticClick(b1, () => activePath);

    cap1.get()!.call(root1El, reused);
    cap1.get()!.call(root1El, reused);
    expect(c1).toBe(2);
    activePath = path2;
    (reused as unknown as { target: EventTarget }).target = b2;
    cap2.get()!.call(root2El, reused);
    expect(c2).toBe(1);
  });

  it('defines currentTarget lazily once across matching ancestors and skips disabled ancestors', () => {
    const defSpy = env.spyOn(Object, 'defineProperty');
    const ctCalls = (e: Event) => defSpy.mock.calls.filter(([obj, prop]) => obj === e && prop === 'currentTarget').length;
    const seen: string[] = [];
    const disabledClicks = vi.fn();
    const { container } = env.mount(() => (
      <section>
        <p><em id="plain">no handler</em></p>
        <div onclick={(e) => seen.push(`div:${(e.currentTarget as Element).tagName}`)}>
          <button onclick={(e) => seen.push(`button:${(e.currentTarget as Element).tagName}`)}>
            <span id="handled">hit</span>
          </button>
        </div>
        <button disabled onclick={disabledClicks}><span id="disabled">off</span></button>
      </section>
    ));

    defSpy.mockClear();
    const plainEv = new MouseEvent('click', { bubbles: true });
    container.querySelector('#plain')!.dispatchEvent(plainEv);
    expect(ctCalls(plainEv)).toBe(0);

    defSpy.mockClear();
    const handledEv = new MouseEvent('click', { bubbles: true });
    container.querySelector('#handled')!.dispatchEvent(handledEv);
    expect(seen).toEqual(['button:BUTTON', 'div:DIV']);
    expect(ctCalls(handledEv)).toBe(1);
    expect(Object.getOwnPropertyDescriptor(handledEv, 'currentTarget')).toBeUndefined();

    defSpy.mockClear();
    const disabledEv = new MouseEvent('click', { bubbles: true });
    container.querySelector('#disabled')!.dispatchEvent(disabledEv);
    expect(disabledClicks).not.toHaveBeenCalled();
    expect(ctCalls(disabledEv)).toBe(0);
  });

  it('cleans up currentTarget on throwing handlers and aborts cleanly on non-configurable currentTarget', () => {
    const seen: string[] = [];
    const { container } = env.mount(() => (
      <div onclick={(e) => seen.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button
          id="throws"
          onclick={(e) => {
            seen.push(`btn:${(e.currentTarget as Element).tagName}`);
            throw new Error('boom');
          }}
        >
          err
        </button>
      </div>
    ));

    const errEv = new MouseEvent('click', { bubbles: true });
    expect(() => container.querySelector('#throws')!.dispatchEvent(errEv)).toThrow('boom');
    expect(seen).toEqual(['btn:BUTTON', 'div:DIV']);
    expect(Object.getOwnPropertyDescriptor(errEv, 'currentTarget')).toBeUndefined();

    seen.length = 0;
    const locked = new MouseEvent('click', { bubbles: true });
    Object.defineProperty(locked, 'currentTarget', { value: null, configurable: false });
    expect(() => container.querySelector('#throws')!.dispatchEvent(locked)).toThrow(TypeError);
    expect(seen).toEqual([]);
  });

  it('handles re-entrant clicks and nested render roots once per handler while respecting stopPropagation', () => {
    const log: string[] = [];
    let otherBtn!: HTMLButtonElement;
    const { container } = env.mount(() => (
      <div onclick={(e) => log.push(`div:${(e.currentTarget as Element).tagName}`)}>
        <button
          id="first"
          onclick={(e) => {
            log.push(`first-before:${(e.currentTarget as Element).id}`);
            otherBtn.click();
            log.push(`first-after:${(e.currentTarget as Element).id}`);
          }}
        >
          first
        </button>
        <button id="second" ref={(el) => (otherBtn = el as HTMLButtonElement)} onclick={(e) => { log.push(`second:${(e.currentTarget as Element).id}`); e.stopPropagation(); }}>
          second
        </button>
      </div>
    ));
    container.querySelector<HTMLButtonElement>('#first')!.click();
    expect(log).toEqual(['first-before:first', 'second:second', 'first-after:first', 'div:DIV']);

    const nestedLog: string[] = [];
    let innerMount!: HTMLDivElement;
    env.mount(() => (
      <div id="outer" onclick={(e) => nestedLog.push(`outer:${(e.currentTarget as Element).id}`)}>
        <div ref={(el) => (innerMount = el as HTMLDivElement)} />
      </div>
    ));
    env.mount(
      () => (
        <div id="inner">
          <button id="bubble" onclick={(e) => nestedLog.push(`inner:${(e.currentTarget as Element).id}`)}>bubble</button>
          <button id="stop" onclick={(e) => { nestedLog.push(`stop:${(e.currentTarget as Element).id}`); e.stopPropagation(); }}>stop</button>
        </div>
      ),
      innerMount,
    );
    innerMount.querySelector<HTMLButtonElement>('#bubble')!.click();
    innerMount.querySelector<HTMLButtonElement>('#stop')!.click();
    expect(nestedLog).toEqual(['inner:bubble', 'outer:outer', 'stop:stop']);
  });

  it('does not double-fire when a microtask checkpoint drains between root and document listeners', async () => {
    const rootEl = env.bodyDiv();
    const capRoot = captureClickListener(rootEl, HTMLElement.prototype);
    const capDoc = captureClickListener(document, Document.prototype);
    let calls = 0;
    try {
      env.mount(() => <button onclick={() => calls++}>trusted</button>, rootEl);
    } finally {
      capRoot.restore();
      capDoc.restore();
    }
    expect(capRoot.get()).toBeTypeOf('function');
    expect(capDoc.get()).toBeTypeOf('function');

    const btn = rootEl.querySelector('button')!;
    const path = [btn, rootEl, document.body, document.documentElement, document, window];
    const trusted = syntheticClick(btn, () => path);
    capRoot.get()!.call(rootEl, trusted);
    expect(calls).toBe(1);
    await Promise.resolve();
    capDoc.get()!.call(document, trusted);
    expect(calls).toBe(1);
  });
});
