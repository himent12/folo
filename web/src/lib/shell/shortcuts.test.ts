// @vitest-environment happy-dom
// Single-key shortcuts preference (WCAG 2.1.4), Escape detail-page back navigation, G-chord state/guards, and shortcutList.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { router } from '$lib/router';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { rowNav } from '$lib/ui/rowNav';
import { backPath, G_CHORD_MS, gChord, installShortcuts, shortcutList, showShortcuts } from './shortcuts';
import { fireKey, hostEl, onShellTeardown, stubMatchMedia, teardownShell } from './testHelpers.testing';

const key = (k: string, init: KeyboardEventInit = {}, el: EventTarget = window) => fireKey(el, k, init);
const palette = vi.fn();
const shortcuts = vi.fn();
const onGChord = vi.fn();
let uninstall!: () => void;

beforeEach(() => {
  palette.mockReset(); shortcuts.mockReset(); onGChord.mockReset();
  uninstall = installShortcuts({ palette, shortcuts, gChord: onGChord });
  onShellTeardown(() => uninstall());
});
afterEach(teardownShell);

describe('single-key shortcuts preference', () => {
  it('is on by default and persists when turned off', () => {
    expect(keyPrefs.singleKeys).toBe(true);
    keyPrefs.singleKeys = false;
    expect(localStorage.getItem('folo.singleKeys')).toBe('off');
    keyPrefs.singleKeys = true;
    expect(localStorage.getItem('folo.singleKeys')).toBe('on');
  });

  it('on: ? opens the shortcuts and N starts a run', () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    key('?'); expect(shortcuts).toHaveBeenCalledOnce();
    key('n'); expect(go).toHaveBeenCalledWith('/runs/new');
  });

  it('touch-only devices get no shortcuts reference: ? does nothing', () => {
    stubMatchMedia((q) => q.includes('hover: none'));
    key('?'); showShortcuts();
    expect(shortcuts).not.toHaveBeenCalled();
  });

  it('off: ?, N and G sequences do nothing; Mod+K still opens the palette', () => {
    keyPrefs.singleKeys = false;
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    for (const k of ['?', 'n', 'g', 'r']) key(k);
    expect(shortcuts).not.toHaveBeenCalled();
    expect(go).not.toHaveBeenCalled();
    key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledOnce();
    showShortcuts(); expect(shortcuts).toHaveBeenCalledOnce();
  });

  it('off: list rows ignore J / K / X but keep the arrow keys', () => {
    const t = hostEl('table');
    t.innerHTML = `<tbody>${[0, 1, 2].map((i) => `<tr data-row data-id="r${i}"><td>r${i}</td></tr>`).join('')}</tbody>`;
    const rows = [...t.querySelectorAll<HTMLTableRowElement>('tr')];
    const toggle = vi.fn(), nav = rowNav(t, { toggle });
    onShellTeardown(() => nav.destroy());
    keyPrefs.singleKeys = false;
    key('j'); expect(document.activeElement).not.toBe(rows[0]);
    rows[0]!.focus();
    key('j', {}, rows[0]!); expect(document.activeElement).toBe(rows[0]);
    key('x', {}, rows[0]!); expect(toggle).not.toHaveBeenCalled();
    key('ArrowDown', {}, rows[0]!); expect(document.activeElement).toBe(rows[1]);
  });
});

describe('Escape on a detail page', () => {
  it('goes back to the list when nothing on the page is using it', () => {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });
    key('Escape'); expect(go).toHaveBeenCalledWith('/runs');
    go.mockClear();

    const b = hostEl('button'); b.focus();
    key('Escape', {}, b); expect(go).not.toHaveBeenCalled();
    b.remove();

    const pop = hostEl('div'); pop.className = 'info-pop open';
    key('Escape'); expect(go).not.toHaveBeenCalled();
    pop.remove();

    const nativePop = hostEl('div'); nativePop.setAttribute('popover', 'auto');
    const origQs = document.querySelector.bind(document);
    vi.spyOn(document, 'querySelector').mockImplementation((sel: string) => (sel === '[popover]:popover-open' ? nativePop : origQs(sel)));
    key('Escape'); expect(go).not.toHaveBeenCalled();
  });

  it('knows where each detail page goes back to', () => {
    expect(['run', 'run-compare', 'model', 'dataset', 'label-jobs', 'label-job', 'runs', 'settings'].map((name) => backPath({ name }))).toEqual([
      '/runs', '/runs', '/models', '/datasets', '/datasets', '/datasets/label', null, null,
    ]);
  });
});

describe('G-chord navigation state and guards', () => {
  it('arms gChord and calls onGChord on bare g, ignores Shift, navigates on target, and clears', () => {
    vi.useFakeTimers();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    expect(gChord.get()).toBe(false);
    key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([true, 1]);
    key('g', { repeat: true }); expect(onGChord).toHaveBeenCalledTimes(1);
    key('Shift', { shiftKey: true }); expect(gChord.get()).toBe(true);
    key('R', { shiftKey: true }); expect(gChord.get()).toBe(false);
    expect(go).toHaveBeenCalledWith('/runs');
  });

  it('cancels gChord on timeout, Escape (without navigating back), blur, and uninstall', () => {
    vi.useFakeTimers();
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    vi.spyOn(router, 'route', 'get').mockReturnValue({ name: 'run', params: { id: 'r' }, query: new URLSearchParams(), path: '/runs/r' });

    key('g'); expect(gChord.get()).toBe(true);
    vi.advanceTimersByTime(G_CHORD_MS); expect(gChord.get()).toBe(false);

    key('g'); expect(gChord.get()).toBe(true);
    key('Escape'); expect(gChord.get()).toBe(false); expect(go).not.toHaveBeenCalled();

    key('g'); expect(gChord.get()).toBe(true);
    window.dispatchEvent(new Event('blur')); expect(gChord.get()).toBe(false);

    key('g'); expect(gChord.get()).toBe(true);
    uninstall(); expect(gChord.get()).toBe(false);
  });

  it('never arms gChord or invokes onGChord while typing, modified (including Shift+G), in an open dialog, or with singleKeys off', () => {
    const input = hostEl('input'); input.focus();
    key('g', {}, input); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
    input.remove();

    key('g', { ctrlKey: true }); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
    key('G', { shiftKey: true }); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);

    const dlg = hostEl('dialog'); dlg.setAttribute('open', '');
    key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
    key('k', { ctrlKey: true }); expect(palette).not.toHaveBeenCalled();
    dlg.className = 'shortcuts'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(1);
    dlg.className = 'palette'; key('k', { ctrlKey: true }); expect(palette).toHaveBeenCalledTimes(2);
    dlg.remove();

    keyPrefs.singleKeys = false;
    key('g'); expect([gChord.get(), onGChord.mock.calls.length]).toEqual([false, 0]);
  });
});

describe('shortcutList reference', () => {
  it('documents Compare 1–4 pin, Escape unpin, and updated B baseline wording', () => {
    expect(shortcutList).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ keys: 'B', group: 'Charts', label: 'Make the next run or entry the baseline (Compare)', single: true }),
        expect.objectContaining({ keys: '1–4', group: 'Charts', label: 'Pin or unpin a run or entry (Compare)', single: true }),
        expect.objectContaining({ keys: 'Escape', group: 'Charts', label: 'Unpin the highlighted run or entry (Compare)', single: true }),
      ]),
    );
  });
});
