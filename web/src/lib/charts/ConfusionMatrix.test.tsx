// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import ConfusionMatrix, { type ConfusionMatrixApi, type ConfusionMatrixProps } from './ConfusionMatrix';
import { createChartEnv, sendKey, sendPtr } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => env.teardown());

function mountCM(props: ConfusionMatrixProps) {
  let api!: ConfusionMatrixApi;
  const { target } = env.mount(() => <ConfusionMatrix {...props} expose={(a) => (api = a)} />);
  return { target, reveal: (r: number, c: number) => api.reveal(r, c), cell: (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)! };
}

describe('ConfusionMatrix', () => {
  it('makes a revealed cell active: focused, marked and stated by the readout', () => {
    const { target, reveal, cell } = mountCM({ classes: ['cat', 'dog'], matrix: [[8, 1, 1], [2, 6, 2], [1, 0, 0]], minCell: 32 });
    reveal(1, 2);
    flushSync();
    const c = cell(1, 2);
    expect(document.activeElement).toBe(c);
    expect(c.classList.contains('pin')).toBe(true);
    expect(c.tabIndex).toBe(0);
    expect(target.querySelectorAll('.cell.pin').length).toBe(1);
    expect(target.querySelector('.readout')!.textContent).toMatch(/dog\s+predicted as\s+background:\s+2 of\s+10\s+\(20%\)/);
  });

  it('labels every share in whole percentages (8, not 8.3), with a dot fallback, and names every cell with its value', () => {
    const { target, cell } = mountCM({ classes: ['bolt', 'nut', 'bearing'], matrix: [[40, 0, 0, 0], [0, 30, 0, 0], [2, 5, 50, 3], [1, 0, 0, 0]], minCell: 32 });
    expect(cell(2, 1).textContent!.trim()).toBe('8');
    expect(cell(2, 3).textContent!.trim()).toBe('5');
    expect(cell(2, 2).textContent!.trim()).toBe('83');
    expect(cell(2, 0).getAttribute('aria-label')).toBe('bearing predicted as bolt: 2 of 60, 3%');
    expect(cell(0, 1).getAttribute('aria-label')).toBe('bolt predicted as nut: 0 of 40, 0%');
    for (const el of target.querySelectorAll('.cell')) expect(el.getAttribute('aria-label')).toMatch(/: \d+ of \d+, (<1|\d+)%$/);
  });

  it('delegates pointer and focus events on the grid root without child flicker and rAF-throttles scroll', () => {
    vi.useFakeTimers();
    env.defer(() => vi.useRealTimers());
    const { target, cell } = mountCM({ classes: ['cat', 'dog'], matrix: [[8, 2, 0], [1, 9, 0], [0, 0, 0]], minCell: 32 });
    const grid = target.querySelector<HTMLElement>('.cm')!;
    const c00 = cell(0, 0);
    const c00Val = c00.querySelector<HTMLElement>('.v')!;
    const c01 = cell(0, 1);

    sendPtr(c00, 'pointerover', { relatedTarget: grid });
    expect(c00.classList.contains('hl')).toBe(true);
    expect(target.querySelector('.readout')!.textContent).toMatch(/cat\s+predicted as\s+cat/);

    sendPtr(c00, 'pointerout', { relatedTarget: c00Val });
    sendPtr(c00Val, 'pointerover', { relatedTarget: c00 });
    expect(c00.classList.contains('hl')).toBe(true);

    c01.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    flushSync();
    expect(c01.classList.contains('pin')).toBe(true);

    sendPtr(c00, 'pointerout', { relatedTarget: target });
    expect(target.querySelector('.readout')!.textContent).toMatch(/cat\s+predicted as\s+dog/);

    c01.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: target }));
    flushSync();
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);

    const rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    for (let i = 0; i < 3; i++) grid.dispatchEvent(new Event('scroll'));
    expect(rafSpy).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(20);
  });

  it('supports Ctrl+Home/Ctrl+End, consumes Escape only while pinned/hovered, ignores Alt+Arrow, and clamps roving focus when classes shrink', () => {
    const classes = signal(['cat', 'dog', 'bird']);
    const matrix = signal([[8, 1, 0, 1], [1, 7, 1, 1], [0, 1, 9, 0], [1, 0, 0, 0]]);
    const { target } = env.mount(() => <ConfusionMatrix classes={classes.get()} matrix={matrix.get()} minCell={32} />);
    const grid = target.querySelector<HTMLElement>('.cm')!;
    const cell = (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)!;

    expect(sendKey(grid, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(sendKey(grid, 'Escape').defaultPrevented).toBe(false);

    sendKey(grid, 'End', { ctrlKey: true });
    const lastCell = cell(3, 3);
    expect(lastCell.tabIndex).toBe(0);
    expect(document.activeElement).toBe(lastCell);
    expect(lastCell.classList.contains('pin')).toBe(true);

    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(grid, 'Escape').defaultPrevented).toBe(false);
      expect(lastCell.classList.contains('pin')).toBe(true);
    });

    expect(sendKey(grid, 'Escape').defaultPrevented).toBe(true);
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);
    lastCell.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    flushSync();
    expect(lastCell.classList.contains('pin')).toBe(true);
    sendKey(grid, 'Escape');
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);
    sendKey(grid, 'ArrowRight');
    expect(lastCell.classList.contains('pin')).toBe(true);

    classes.set(['cat']);
    matrix.set([[5, 1], [0, 0]]);
    flushSync();
    const clampedCell = cell(1, 1);
    expect(clampedCell.tabIndex).toBe(0);
    expect(document.activeElement).toBe(clampedCell);
    expect(target.querySelectorAll('.cell[tabindex="0"]')).toHaveLength(1);

    env.withBlocker(document.createElement('button'), () => {
      const outside = document.body.lastElementChild as HTMLButtonElement;
      outside.focus();
      classes.set([]);
      matrix.set([[0]]);
      flushSync();
      expect(document.activeElement).toBe(outside);
      expect(cell(0, 0).tabIndex).toBe(0);
    });

    classes.set(['cat', 'dog']);
    matrix.set([[8, 1, 1], [1, 7, 2], [0, 0, 0]]);
    flushSync();
    sendKey(grid, 'End', { ctrlKey: true });
    expect(cell(2, 2).tabIndex).toBe(0);
    sendKey(grid, 'Home', { ctrlKey: true });
    expect(cell(0, 0).tabIndex).toBe(0);
  });
});
