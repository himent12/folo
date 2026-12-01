// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { forgetRows, navRows, rowNav, settleTabStop, stepRow, type RowNavOptions } from './rowNav';
import { fireKey, hostEl, onTeardown, teardownUi } from './testHelpers.testing';

afterEach(() => {
  teardownUi();
  forgetRows();
});

function table(n: number) {
  const t = hostEl('table');
  t.innerHTML = `<tbody>${Array.from({ length: n }, (_, i) => `<tr data-row data-id="r${i}"><td><a href="#/r${i}">r${i}</a></td></tr>`).join('')}</tbody>`;
  return { t, rows: [...t.querySelectorAll<HTMLTableRowElement>('tr')] };
}

const attachNav = (t: HTMLElement, opts?: RowNavOptions) => {
  const nav = rowNav(t, opts);
  onTeardown(() => nav.destroy());
  return nav;
};

describe('stepRow / settleTabStop', () => {
  const rows = [1, 2, 3].map(() => document.createElement('tr'));

  it('steps and clamps', () => {
    expect(stepRow(rows, rows[0]!, 1)).toBe(rows[1]);
    expect(stepRow(rows, rows[2]!, 1)).toBe(rows[2]);
    expect(stepRow(rows, rows[0]!, -1)).toBe(rows[0]);
    expect(stepRow(rows, null, 1)).toBe(rows[0]);
    expect(stepRow(rows, rows[1]!, 'last')).toBe(rows[2]);
    expect(stepRow([], null, 1)).toBeUndefined();
  });

  it('gives exactly one row the tab stop', () => {
    settleTabStop(rows, rows[1]);
    expect(rows.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
    settleTabStop(rows, document.createElement('tr'));
    expect(rows.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
  });
});

describe('rowNav', () => {
  it('moves a roving focus with J / K and the arrows, and opens with Enter', () => {
    const { t, rows } = table(3);
    attachNav(t);
    expect(rows.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    rows[0]!.focus();
    fireKey(rows[0]!, 'j');
    expect(document.activeElement).toBe(rows[1]);
    expect(rows.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
    fireKey(rows[1]!, 'ArrowDown');
    expect(document.activeElement).toBe(rows[2]);
    fireKey(rows[2]!, 'k');
    fireKey(rows[1]!, 'ArrowUp');
    expect(document.activeElement).toBe(rows[0]);
    const open = vi.fn();
    rows[0]!.addEventListener('click', open);
    fireKey(rows[0]!, 'Enter');
    expect(open).toHaveBeenCalledOnce();
  });

  it('toggles with X only when asked to, and leaves keys inside a row alone', () => {
    const { t, rows } = table(2);
    const toggle = vi.fn();
    attachNav(t, { toggle });
    rows[1]!.focus();
    fireKey(rows[1]!, 'x');
    expect(toggle).toHaveBeenCalledWith(rows[1]);
    const link = rows[1]!.querySelector('a')!;
    link.focus();
    expect(fireKey(link, 'k').defaultPrevented).toBe(false);
    expect(document.activeElement).toBe(link);
  });

  it('enters the list with J when nothing has focus, but not while typing or with a dialog open', () => {
    const { t, rows } = table(2);
    attachNav(t);
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(document.body, 'j');
    expect(document.activeElement).toBe(rows[0]);

    const input = hostEl('input');
    input.focus();
    fireKey(input, 'j');
    expect(document.activeElement).toBe(input);

    input.blur();
    const dialog = hostEl('dialog');
    dialog.setAttribute('open', '');
    fireKey(document.body, 'j');
    expect(document.activeElement).not.toBe(rows[0]);
  });

  it('starts again on the row it was last on when the list comes back, once that row is there (shell F6)', async () => {
    location.hash = '#/runs';
    const first = table(4);
    const nav1 = attachNav(first.t);
    first.rows[0]!.focus();
    fireKey(first.rows[0]!, 'j');
    fireKey(first.rows[1]!, 'j');
    fireKey(first.rows[2]!, 'Enter');
    nav1.destroy();
    first.t.remove();

    const again = hostEl('table');
    attachNav(again);
    again.innerHTML = `<tbody>${[0, 1, 2, 3].map((i) => `<tr data-row data-id="r${i}"></tr>`).join('')}</tbody>`;
    await new Promise((r) => setTimeout(r));
    const rows = [...again.querySelectorAll<HTMLElement>('tr')];
    expect(rows.map((r) => r.tabIndex)).toEqual([-1, -1, 0, -1]);
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(window, 'j');
    expect(document.activeElement).toBe(rows[2]);
    fireKey(rows[2]!, 'j');
    expect(document.activeElement).toBe(rows[3]);

    location.hash = '#/models';
    const other = table(3);
    attachNav(other.t);
    expect(other.rows.map((r) => r.tabIndex)).toEqual([0, -1, -1]);
  });

  it('restores a row by its id, not its name: two rows can share a name (review of #223)', () => {
    location.hash = '#/datasets';
    const make = () => {
      const t = hostEl('table');
      t.setAttribute('aria-label', 'Datasets');
      t.innerHTML = `<tbody>${['ds_a', 'ds_b', 'ds_c'].map((id) => `<tr data-row data-id="${id}" aria-label="shapes"></tr>`).join('')}</tbody>`;
      return { t, rows: [...t.querySelectorAll<HTMLElement>('tr')] };
    };
    const first = make();
    const nav = attachNav(first.t);
    first.rows[1]!.focus();
    nav.destroy();
    first.t.remove();
    const again = make();
    attachNav(again.t);
    expect(again.rows.map((r) => r.tabIndex)).toEqual([-1, 0, -1]);
  });

  it('short-circuits hidden containers in navRows and skips CSS-hidden rows on step', () => {
    const { t, rows } = table(4);
    const rootVis = vi.fn().mockReturnValue(false);
    const rowVis = rows.map(() => vi.fn().mockReturnValue(true));
    Object.defineProperty(t, 'checkVisibility', { value: rootVis, configurable: true });
    rows.forEach((r, i) => Object.defineProperty(r, 'checkVisibility', { value: rowVis[i], configurable: true }));

    expect(navRows(t)).toEqual([]);
    expect(rootVis).toHaveBeenCalledTimes(1);
    for (const spy of rowVis) expect(spy).not.toHaveBeenCalled();

    rootVis.mockReturnValue(true);
    rowVis[1]!.mockReturnValue(false);
    rows[3]!.hidden = true;
    expect(navRows(t)).toEqual([rows[0], rows[2]]);

    attachNav(t);
    rows[0]!.focus();
    for (const spy of rowVis) spy.mockClear();
    fireKey(rows[0]!, 'ArrowDown');
    expect(document.activeElement).toBe(rows[2]);
    expect(rows.slice(0, 3).map((r) => r.tabIndex)).toEqual([-1, -1, 0]);
    expect(rowVis[0]).not.toHaveBeenCalled();
    expect(rowVis[1]).toHaveBeenCalledTimes(1);
    expect(rowVis[2]).toHaveBeenCalledTimes(1);
  });

  it('skips settle when mutations only update cell contents and checks only the next row on keypress', async () => {
    const { t, rows } = table(4);
    const rootVis = vi.fn().mockReturnValue(true);
    const rowVis = rows.map(() => vi.fn().mockReturnValue(true));
    Object.defineProperty(t, 'checkVisibility', { value: rootVis, configurable: true });
    rows.forEach((r, i) => Object.defineProperty(r, 'checkVisibility', { value: rowVis[i], configurable: true }));

    attachNav(t);
    expect(rootVis).toHaveBeenCalledTimes(1);

    const badge = document.createElement('span');
    badge.textContent = 'epoch 4';
    rows[0]!.querySelector('td')!.appendChild(badge);
    await new Promise((r) => setTimeout(r, 0));
    expect(rootVis).toHaveBeenCalledTimes(1);

    rows[0]!.focus();
    rootVis.mockClear();
    for (const spy of rowVis) spy.mockClear();
    fireKey(rows[0]!, 'j');
    expect(document.activeElement).toBe(rows[1]);
    expect(rootVis).toHaveBeenCalledTimes(1);
    expect(rowVis[1]).toHaveBeenCalledTimes(1);
    expect(rowVis[2]).not.toHaveBeenCalled();
    expect(rowVis[3]).not.toHaveBeenCalled();

    const extra = document.createElement('tr');
    extra.setAttribute('data-row', '');
    extra.dataset.id = 'r4';
    t.querySelector('tbody')!.appendChild(extra);
    await new Promise((r) => setTimeout(r, 0));
    expect(rootVis).toHaveBeenCalledTimes(2);
    expect(extra.tabIndex).toBe(-1);
  });
});
