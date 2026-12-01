// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { backdropClose, OPEN_GRACE_MS } from './backdrop';
import { teardownUi } from './testHelpers.testing';

describe('backdropClose', () => {
  let dialog: HTMLDialogElement;
  let inside: HTMLElement;
  let closed: number;
  let b: ReturnType<typeof backdropClose>;

  const pagePress = (x: number, y: number) => {
    document.dispatchEvent(new PointerEvent('pointerdown', { clientX: x, clientY: y }));
    document.dispatchEvent(new PointerEvent('pointerup', { clientX: x, clientY: y }));
  };
  const press = (down: Element, up: Element, x = 100, y = 100) => {
    b.onpointerdown({ target: down, clientX: x, clientY: y } as unknown as PointerEvent);
    b.onclick({ target: up } as unknown as MouseEvent);
  };

  beforeEach(() => {
    vi.useFakeTimers();
    dialog = document.createElement('dialog');
    inside = dialog.appendChild(document.createElement('button'));
    closed = 0;
    b = backdropClose(() => dialog, () => closed++);
  });
  afterEach(teardownUi);

  it('ignores the rest of the double-click that opened it, then closes on a press outside', () => {
    pagePress(100, 100);
    b.opened();
    vi.advanceTimersByTime(120);
    press(dialog, dialog, 101, 99);
    expect(closed).toBe(0);

    vi.advanceTimersByTime(OPEN_GRACE_MS);
    press(inside, dialog);
    expect(closed).toBe(0);
    press(dialog, dialog);
    expect(closed).toBe(1);
  });

  it('selects nothing with the rest of the opening double-click, and leaves later presses alone', () => {
    const mousedown = () => {
      const e = new MouseEvent('mousedown', { cancelable: true, detail: 2 });
      b.onmousedown(e);
      return e.defaultPrevented;
    };
    pagePress(100, 100);
    b.opened();
    vi.advanceTimersByTime(120);
    b.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent);
    expect(mousedown()).toBe(true);
    vi.advanceTimersByTime(OPEN_GRACE_MS);
    b.onpointerdown({ target: inside, clientX: 102, clientY: 101 } as unknown as PointerEvent);
    expect(mousedown()).toBe(false);
  });

  it('closes on the first press outside when the keyboard or code opened it (Ctrl+K)', () => {
    pagePress(100, 100);
    vi.advanceTimersByTime(2000);
    b.opened();
    vi.advanceTimersByTime(50);
    press(dialog, dialog);
    expect(closed).toBe(1);
  });

  it('lets through only the press that continues the opening one: elsewhere, or a second one, closes', () => {
    pagePress(100, 100);
    b.opened();
    vi.advanceTimersByTime(450);
    press(dialog, dialog, 600, 400);
    expect(closed).toBe(1);

    pagePress(100, 100);
    b.opened();
    vi.advanceTimersByTime(100);
    press(inside, inside, 100, 100);
    vi.advanceTimersByTime(100);
    press(dialog, dialog, 100, 100);
    expect(closed).toBe(2);
  });
});
