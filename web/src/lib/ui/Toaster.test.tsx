// @vitest-environment happy-dom
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import Toaster from './Toaster';
import { fireFocus, firePointer, hostEl, mountUi, teardownUi } from './testHelpers.testing';

const flyState = vi.hoisted(() => ({ duration: 0 }));
vi.mock('fw', async (orig) => ({ ...(await orig<typeof import('fw')>()), fly: () => (flyState.duration ? { duration: flyState.duration } : {}) }));
import { toast, TOAST_MS } from './toast';

afterEach(() => { flyState.duration = 0; teardownUi(); });

function setup() {
  const field = hostEl('input');
  const { unmount } = mountUi(() => <Toaster />);
  field.focus();
  return { field, unmount };
}

const focusClose = (sel = '.toast .close', from: EventTarget | null = null) => {
  const close = document.querySelector<HTMLButtonElement>(sel)!;
  close.focus();
  fireFocus(close, 'focusin', from);
  return close;
};

const hasToast = (id: number) => toast.items.some((t) => t.id === id);

const hoverStack = (ms: number) => {
  const section = document.querySelector<HTMLElement>('.toaster')!;
  firePointer(section, 'pointerenter', { bubbles: false });
  vi.advanceTimersByTime(ms);
  firePointer(section, 'pointerleave', { bubbles: false });
};

function stubOutro(row: HTMLElement) {
  const anims: { onfinish: (() => void) | null; cancel(): void; finished: Promise<void>; currentTime: number }[] = [];
  row.animate = (() => {
    const a = { onfinish: null as (() => void) | null, cancel() {}, finished: Promise.resolve(), currentTime: 0 };
    anims.push(a);
    return a;
  }) as unknown as typeof row.animate;
  return anims;
}

describe('Toaster and focus', () => {
  it('showing and auto-closing a toast leaves focus where it was', () => {
    const { field } = setup();
    const id = toast.info('Saved');
    flush();
    expect(document.querySelector('.toast')).not.toBeNull();
    expect(document.activeElement).toBe(field);
    toast.dismiss(id);
    flush();
    expect(document.activeElement).toBe(field);
  });

  it('a mouse press on its buttons does not move focus into the toast', () => {
    setup();
    toast.error(new Error('boom'), 'Prediction failed');
    flush();
    const down = new MouseEvent('mousedown', { bubbles: true, cancelable: true });
    document.querySelector<HTMLButtonElement>('.toast .close')!.dispatchEvent(down);
    expect(down.defaultPrevented).toBe(true);
  });

  it('closing the toast that holds keyboard focus hands focus back, not to <body>', () => {
    const { field } = setup();
    toast.info('Copy failed', 'Your browser blocked clipboard access.');
    flush();
    focusClose('.toast .close', field).click();
    flush();
    expect(document.activeElement).toBe(field);
  });

  it('nothing auto-dismisses while focus is in the stack', () => {
    vi.useFakeTimers();
    setup();
    const id = toast.show({ tone: 'info', title: 'Hold', timeout: 20 });
    flush();
    focusClose();
    vi.advanceTimersByTime(60);
    expect(hasToast(id)).toBe(true);
  });

  it('a toast shown while the stack is held waits too', () => {
    vi.useFakeTimers();
    setup();
    toast.show({ tone: 'info', title: 'First', timeout: 0 });
    flush();
    focusClose();
    const later = toast.show({ tone: 'info', title: 'Later', timeout: 20 });
    vi.advanceTimersByTime(60);
    expect(hasToast(later)).toBe(true);
  });

  it('closing another toast by mouse leaves keyboard focus in the one that holds it', () => {
    const { field } = setup();
    toast.show({ tone: 'info', title: 'A', timeout: 0 });
    toast.show({ tone: 'info', title: 'B', timeout: 0 });
    flush();
    const [closeA, closeB] = [...document.querySelectorAll<HTMLButtonElement>('.toast .close')];
    closeA!.focus();
    fireFocus(closeA!, 'focusin', field);
    closeB!.click();
    flush();
    expect(document.activeElement).toBe(closeA);
  });

  it('releases hold and restores focus when a focused toast is dismissed programmatically', () => {
    vi.useFakeTimers();
    const { field } = setup();
    const id = toast.show({ tone: 'info', title: 'Scoped', key: 'op', timeout: 50 });
    const other = toast.show({ tone: 'info', title: 'Other', timeout: 50 });
    flush();
    const close = focusClose(`[data-toast="${id}"] .close`, field);
    expect(document.activeElement).toBe(close);
    toast.clear('op');
    flush();
    expect(document.activeElement).toBe(field);
    vi.advanceTimersByTime(3000);
    expect(hasToast(other)).toBe(false);
  });

  it('releases hold and restores focus immediately on programmatic dismissal even while the outro keeps the row attached', () => {
    vi.useFakeTimers();
    flyState.duration = 160;
    const { field } = setup();
    const id = toast.show({ tone: 'info', title: 'Outro', key: 'op', timeout: 50 });
    const other = toast.show({ tone: 'info', title: 'Other', timeout: 50 });
    flush();
    const row = document.querySelector<HTMLLIElement>(`[data-toast="${id}"]`)!;
    stubOutro(row);
    const close = focusClose(`[data-toast="${id}"] .close`, field);
    expect(document.activeElement).toBe(close);

    toast.clear('op');
    flush();
    expect(row.isConnected).toBe(true);
    expect(document.activeElement).toBe(field);
    vi.advanceTimersByTime(3000);
    expect(hasToast(other)).toBe(false);
  });

  it('releases toast hold on unmount', () => {
    vi.useFakeTimers();
    const { unmount } = setup();
    const id = toast.show({ tone: 'info', title: 'Hold me', timeout: 50 });
    flush();
    focusClose();
    unmount();
    vi.advanceTimersByTime(3000);
    expect(hasToast(id)).toBe(false);
  });
});

describe('Toast timing and announcement', () => {
  it('every toast expires: a note soon, one with an action later, an error later still (models F6)', () => {
    vi.useFakeTimers();
    const plain = toast.info('Saved');
    const act = toast.success('Run finished', undefined, { label: 'Open run', run: () => {} });
    const err = toast.error(new Error('nope'), 'Prediction failed');
    const by = (id: number) => toast.items.find((t) => t.id === id)?.timeout;
    expect(by(plain)! < by(act)! && by(act)! < by(err)!).toBe(true);
    const shown = () => toast.items.map((t) => t.id);
    vi.advanceTimersByTime(TOAST_MS.note);
    expect(shown()).toEqual([act, err]);
    vi.advanceTimersByTime(TOAST_MS.action - TOAST_MS.note);
    expect(shown()).toEqual([err]);
    vi.advanceTimersByTime(TOAST_MS.error - TOAST_MS.action);
    expect(shown()).toEqual([]);
  });

  it("the same action's next report takes an error's place, and the same toast twice is shown once", () => {
    toast.error(new Error('Unsupported image'), 'Prediction failed', { key: 'predict' });
    toast.error(new Error('Unsupported image'), 'Prediction failed', { key: 'predict' });
    expect(toast.items.map((t) => t.title)).toEqual(['Prediction failed']);
    toast.success('Detected 3 objects', undefined, undefined, { key: 'predict' });
    expect(toast.items.map((t) => t.title)).toEqual(['Detected 3 objects']);
    toast.info('Copied');
    toast.info('Copied');
    toast.info('Copied');
    expect(toast.items.map((t) => t.title)).toEqual(['Detected 3 objects', 'Copied']);
  });

  it('each toast is its own live region; the list is not one', () => {
    setup();
    toast.info('Saved');
    toast.error(new Error('nope'));
    flush();
    expect(document.querySelector('.toaster ol')?.hasAttribute('aria-live')).toBe(false);
    expect([...document.querySelectorAll('.toast')].map((t) => t.getAttribute('role'))).toEqual(['status', 'alert']);
  });

  it('pauses and resumes remaining time on hover instead of cutting a fresh error toast to 2.5 s', async () => {
    vi.useFakeTimers();
    setup();
    await Promise.resolve();
    const id = toast.error(new Error('boom'), 'Run failed');
    flush();
    vi.advanceTimersByTime(100);
    hoverStack(400);
    vi.advanceTimersByTime(15_000);
    expect(hasToast(id)).toBe(true);
    vi.advanceTimersByTime(4900);
    expect(hasToast(id)).toBe(false);
  });

  it('keeps at least a 2.5 s reading grace window when unhovering a nearly-expired toast', async () => {
    vi.useFakeTimers();
    setup();
    await Promise.resolve();
    const id = toast.info('Saved');
    flush();
    vi.advanceTimersByTime(5500);
    hoverStack(500);
    vi.advanceTimersByTime(2000);
    expect(hasToast(id)).toBe(true);
    vi.advanceTimersByTime(600);
    expect(hasToast(id)).toBe(false);
  });

  it('publishes --toast-h while a toast is rendered (including during its exit outro) and clears it once removed or unmounted', async () => {
    flyState.duration = 160;
    const { unmount } = setup();
    Object.defineProperty(document.querySelector<HTMLElement>('.toaster')!, 'offsetHeight', { configurable: true, value: 70 });
    const toastH = () => document.documentElement.style.getPropertyValue('--toast-h');

    const id = toast.success('JSON exported', 'Saved Model A/B comparison JSON.');
    flush();
    expect(toastH()).toBe('86px');

    const row = document.querySelector<HTMLLIElement>(`[data-toast="${id}"]`)!;
    const anims = stubOutro(row);
    toast.dismiss(id);
    flush();
    await vi.waitFor(() => expect(anims.at(-1)?.onfinish).toBeTypeOf('function'));
    expect(row.isConnected).toBe(true);
    expect(toastH()).toBe('86px');

    anims.at(-1)!.onfinish!();
    anims.at(-1)!.onfinish!();
    await vi.waitFor(() => { expect(row.isConnected).toBe(false); expect(toastH()).toBe(''); });

    toast.info('Still open');
    flush();
    expect(toastH()).toBe('86px');
    unmount();
    expect(toastH()).toBe('');
  });
});
