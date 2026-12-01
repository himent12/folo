// @vitest-environment happy-dom
// Labeling editor keyboard ergonomics: 1–9 quick class selection, hint strip, undo/redo depth tooltips, and U next-unlabeled shortcut.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import EditorHints from './EditorHints';
import { asking, click, editor, inEditor, openEditor, pressKey, q, qa, until, useLabelDom } from './testHelpers';

const env = useLabelDom();
const byAria = (label: string) => q<HTMLButtonElement>(`button[aria-label="${label}"]`, editor()!);
const chips = () => qa<HTMLButtonElement>('.class-keys button.ck', editor()!);
const hoverTip = (el: Element) => {
  el.dispatchEvent(new PointerEvent('pointerenter', { bubbles: true }));
  vi.advanceTimersByTime(500);
  const text = document.getElementById('folo-tooltip')?.textContent ?? '';
  el.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true }));
  vi.advanceTimersByTime(200);
  return text;
};

describe('Labeling editor: 1–9 quick class selection and hint strip', () => {
  it('switches active draw class with 1–9 even when no box is selected, and reclassifies when selected', async () => {
    await openEditor(env, '1');
    expect(chips().length).toBeGreaterThanOrEqual(2);
    expect(editor()!.querySelector('.class-keys')?.hasAttribute('data-scrolls')).toBe(true);
    expect(editor()!.querySelector('.key-strip')?.textContent).toContain('Undo');

    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');
    pressKey('2');
    expect(chips()[1]!.getAttribute('aria-pressed')).toBe('true');

    click(inEditor('Add box'));
    const firstBoxLabel = () => editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label') ?? '';
    const [firstClass, secondClass] = [0, 1].map((i) => chips()[i]!.querySelector('.cname')!.textContent!.trim());
    expect(firstBoxLabel()).toContain(secondClass);

    pressKey('1');
    expect(firstBoxLabel()).toContain(firstClass);
    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');

    click(chips()[1]);
    expect(firstBoxLabel()).toContain(secondClass);
  });

  it('guards 1–9 hotkeys while typing inside the agent note input', async () => {
    await openEditor(env, '1');
    click(inEditor('Add box'));
    const firstClass = chips()[0]!.querySelector('.cname')!.textContent!.trim();
    const noteInput = q<HTMLInputElement>('input[placeholder*="differently"]', editor()!);
    noteInput.focus();
    expect(pressKey('2', {}, noteInput).defaultPrevented).toBe(false);
    expect(editor()!.querySelector('.boxes button.on')?.getAttribute('aria-label')).toContain(firstClass);
    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');
  });
});

describe('Labeling editor: Undo/Redo stack depth and disabled tooltips', () => {
  it('displays live undo/redo stack depth and contextual tooltips across edits', async () => {
    vi.useFakeTimers();
    await openEditor(env, '1');
    const undoBtn = byAria('Undo');
    const redoBtn = byAria('Redo');
    const depth = () => editor()!.querySelector('.hist-depth')?.textContent?.trim();
    expect([undoBtn.disabled, redoBtn.disabled]).toEqual([true, true]);
    expect([undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off')]).toEqual([true, true]);
    expect(depth()).toBeUndefined();
    expect(hoverTip(undoBtn.parentElement!)).toContain('Nothing to undo');

    click(inEditor('Add box'));
    pressKey('2');
    expect([undoBtn.parentElement!.classList.contains('off'), redoBtn.parentElement!.classList.contains('off')]).toEqual([false, true]);
    expect(depth()).toBe('History: 2 undo · 0 redo');

    click(undoBtn);
    expect(depth()).toBe('History: 1 undo · 1 redo');
    expect(hoverTip(undoBtn.parentElement!)).toContain('Undo (1 step)');

    click(undoBtn);
    expect(depth()).toBe('History: 0 undo · 2 redo');
    expect(redoBtn.parentElement!.classList.contains('off')).toBe(false);
    expect(hoverTip(redoBtn.parentElement!)).toContain('Redo (2 steps)');

    click(inEditor('Add box'));
    expect(depth()).toBe('History: 1 undo · 0 redo');
    expect(redoBtn.parentElement!.classList.contains('off')).toBe(true);
  });

  it('blocks 1–9 keys and shows locked tooltips while the agent is labeling', async () => {
    vi.useFakeTimers();
    const orig = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => {
      const page = await orig(jobId, query);
      return { ...page, images: page.images.map((im) => (im.id === '1' ? { ...im, status: 'labeling' as const } : im)) };
    });
    await openEditor(env, '1');
    expect(chips()[0]!.disabled).toBe(true);
    pressKey('2');
    expect(chips()[0]!.getAttribute('aria-pressed')).toBe('true');
    const undoWrap = byAria('Undo').parentElement!;
    expect(undoWrap.classList.contains('off')).toBe(true);
    expect(hoverTip(undoWrap)).toContain('Undo unavailable while the agent is labeling');
  });
});

describe('EditorHints: overflow scroll, class bounds, and touch mode', () => {
  it('scrolls an overflowing chip strip to keep the active class in view', () => {
    const active = signal(0);
    const classes = Array.from({ length: 10 }, (_, i) => `c${i + 1}`);
    env.mount(() => <EditorHints classes={classes} activeClass={active.get()} hasSelection={false} disabled={false} touch={false} onselectclass={() => {}} />);
    const strip = q<HTMLDivElement>('.class-keys', env.target);
    const allChips = qa<HTMLButtonElement>('button.ck', strip);
    expect(allChips).toHaveLength(9);
    expect(env.target.querySelector('.key-strip')?.getAttribute('role')).toBe('group');

    Object.defineProperty(strip, 'clientWidth', { configurable: true, value: 300 });
    Object.defineProperty(strip, 'scrollWidth', { configurable: true, value: 900 });
    strip.scrollLeft = 0;
    strip.getBoundingClientRect = () => new DOMRect(0, 0, 300, 32);
    allChips.forEach((chip, i) => { chip.getBoundingClientRect = () => new DOMRect(i * 100 - strip.scrollLeft, 0, 90, 28); });

    active.set(8);
    flushSync();
    expect(strip.scrollLeft).toBeGreaterThanOrEqual(590);
    expect(strip.scrollLeft).toBeLessThanOrEqual(600);
    active.set(0);
    flushSync();
    expect(strip.scrollLeft).toBe(0);
  });

  it('handles empty classes and hides keyboard hints + keycaps in touch mode', () => {
    env.mount(() => <EditorHints classes={[]} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect(env.target.querySelector('.class-keys')).toBeNull();
    expect(env.target.querySelector('.key-strip')).toBeNull();

    env.mount(() => <EditorHints classes={['A', 'B']} activeClass={0} hasSelection={false} disabled={false} touch onselectclass={() => {}} />);
    expect(qa('.class-keys button.ck', env.target)).toHaveLength(2);
    expect(env.target.querySelector('.class-keys .kbd')).toBeNull();
    expect(env.target.querySelector('.key-strip')).toBeNull();
  });
});

describe('Labeling editor: U next-unlabeled shortcut', () => {
  it('jumps to the next pending or failed image wrapping around, skipping labeled and labeling images', async () => {
    const statuses = ['pending', 'labeled', 'labeling', 'failed', 'labeled'] as const;
    const orig = env.api.labelImages.bind(env.api);
    vi.spyOn(env.api, 'labelImages').mockImplementation(async (jobId, query) => {
      const page = await orig(jobId, query);
      return { ...page, total: 5, images: page.images.slice(0, 5).map((im, i) => ({ ...im, status: statuses[i]! })) };
    });
    await openEditor(env, '1');
    expect(editor()!.querySelector('.key-strip')?.textContent).toContain('Next unlabeled');

    expect(pressKey('u').defaultPrevented).toBe(true);
    await until(() => router.route.query.get('image') === '4', 'jumped to 4');
    expect(pressKey('U').defaultPrevented).toBe(true);
    await until(() => router.route.query.get('image') === '1', 'wrapped to 1');
  });

  it('guards U while typing in inputs, respects unsaved changes prompt, and reports when no unlabeled images remain', async () => {
    await openEditor(env, '1');
    const noteInput = q<HTMLInputElement>('input[placeholder*="differently"]', editor()!);
    noteInput.focus();
    expect(pressKey('u', {}, noteInput).defaultPrevented).toBe(false);
    expect(router.route.query.get('image')).toBe('1');

    click(inEditor('Add box'));
    expect(pressKey('u').defaultPrevented).toBe(true);
    expect(asking()).toBeDefined();
    expect(router.route.query.get('image')).toBe('1');

    hub.api = new MockApi('normal', 0);
    await openEditor(env, '1', 'lb_51d0');
    expect(pressKey('u').defaultPrevented).toBe(true);
    expect(router.route.query.get('image')).toBe('1');
    expect(editor()!.querySelector('[role="status"]')?.textContent).toContain('No more unlabeled images');
  });
});
