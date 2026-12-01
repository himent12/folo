// @vitest-environment happy-dom
import { flush as flushSync, tick } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import ClassPicker from './ClassPicker';
import { click, pressKey, q, qa, useDatasetDom } from './testHelpers';

describe('ClassPicker', () => {
  const env = useDatasetDom();
  const trigger = () => q<HTMLButtonElement>('button[aria-haspopup="listbox"]', env.target);

  it('labels counts as boxes and supports keyboard type-ahead with IME safety', () => {
    env.open(ClassPicker, { classes: ['circle', 'square'], counts: [1441, 1], value: undefined, onchange: () => {} });
    click(trigger());
    expect(qa('[role="option"]', env.target).map((o) => o.querySelector('.n')!.textContent!.trim())).toEqual(['boxes', '1,441 boxes', '1 box']);

    env.open(ClassPicker, { classes: ['person', 'tie', 'tennis racket', 'toaster', 'toothbrush', 'teddy bear'], value: undefined, onchange: () => {} });
    click(trigger());
    const list = () => q<HTMLElement>('[role="listbox"]', env.target);
    const focused = () => document.activeElement?.querySelector('.name')?.textContent;
    vi.useFakeTimers({ toFake: ['Date'] });
    env.onCleanup(() => void vi.useRealTimers());

    pressKey(list(), 't');
    expect(focused()).toBe('tie');
    pressKey(list(), 'o');
    pressKey(list(), 'o');
    expect(focused()).toBe('toothbrush');
    for (const want of ['teddy bear', 'tie', 'tennis racket']) {
      vi.advanceTimersByTime(1500);
      pressKey(list(), 't');
      expect(focused()).toBe(want);
    }
    vi.advanceTimersByTime(1500);
    const composing = pressKey(list(), 'p', { isComposing: true });
    expect([composing.defaultPrevented, focused()]).toEqual([false, 'tennis racket']);
    pressKey(list(), 't');
    pressKey(list(), 'Escape');
    click(trigger());
    pressKey(list(), 'p');
    expect(focused()).toBe('person');
  });

  it('opens on ArrowDown, closes on Escape without bubbling, closes on outside focus, and ignores post-unmount tick', async () => {
    const outside = document.body.appendChild(document.createElement('button'));
    env.onCleanup(() => outside.remove());
    env.open(ClassPicker, { classes: ['circle', 'square'], value: undefined, onchange: () => {} });

    const winEsc = vi.fn();
    const onWin = (e: KeyboardEvent) => e.key === 'Escape' && winEsc(e);
    window.addEventListener('keydown', onWin);
    env.onCleanup(() => window.removeEventListener('keydown', onWin));

    trigger().focus();
    pressKey(trigger(), 'ArrowDown');
    await tick();
    expect(q('[role="listbox"]', env.target)).not.toBeNull();

    trigger().focus();
    pressKey(trigger(), 'ArrowDown');
    expect(document.activeElement?.getAttribute('role')).toBe('option');

    trigger().focus();
    pressKey(trigger(), 'Escape');
    expect([q('[role="listbox"]', env.target), document.activeElement === trigger(), winEsc.mock.calls.length]).toEqual([null, true, 0]);

    click(trigger());
    await tick();
    expect(q('[role="listbox"]', env.target)).not.toBeNull();
    q('.picker', env.target).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outside }));
    flushSync();
    expect(q('[role="listbox"]', env.target)).toBeNull();

    outside.focus();
    click(trigger());
    env.unmount();
    outside.focus();
    await tick();
    expect(document.activeElement).toBe(outside);
  });
});
