// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import Dialog from './Dialog';
import { hostEl, mountUi, stubDialogPolyfill, stubMatchMedia, teardownUi } from './testHelpers.testing';

beforeEach(() => {
  stubDialogPolyfill();
  if (!window.matchMedia) stubMatchMedia(() => false);
});
afterEach(teardownUi);

function setupDialog(oncloseImpl?: () => void) {
  const opener = hostEl('button');
  opener.textContent = 'Open';
  opener.focus();
  expect(document.activeElement).toBe(opener);
  const open = signal(true);
  const onclose = vi.fn(oncloseImpl);
  const { target, unmount } = mountUi(() => <Dialog open={open.get()} title="Confirm" onclose={onclose} />);
  const dialog = target.querySelector<HTMLDialogElement>('dialog')!;
  return { opener, open, onclose, dialog, unmount };
}

describe('Dialog focus return', () => {
  it('returns focus to the opener on normal close and invokes onclose', () => {
    const { opener, onclose, dialog } = setupDialog();
    expect(dialog.open).toBe(true);
    expect(document.activeElement).toBe(dialog);

    dialog.open = false;
    dialog.dispatchEvent(new Event('close'));
    flush();
    expect(onclose).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(opener);
  });

  it('returns focus to the opener when unmounted while open without invoking onclose', () => {
    const { opener, onclose, dialog, unmount } = setupDialog();
    expect(dialog.open).toBe(true);
    expect(document.activeElement).toBe(dialog);

    unmount();
    expect(onclose).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(opener);
  });

  it('closes and notifies onclose synchronously on cancel and Close click before an async native close event fires', () => {
    const { opener, open, onclose, dialog } = setupDialog(() => open.set(false));
    expect(dialog.open).toBe(true);
    vi.spyOn(dialog, 'close').mockImplementation(() => { dialog.open = false; });

    const cancel = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(cancel);
    expect(cancel.defaultPrevented).toBe(true);
    expect(dialog.open).toBe(false);
    expect(onclose).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(opener);

    dialog.dispatchEvent(new Event('close'));
    expect(onclose).toHaveBeenCalledTimes(1);

    open.set(true);
    flush();
    expect(dialog.open).toBe(true);
    dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!.click();
    expect(dialog.open).toBe(false);
    expect(onclose).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toBe(opener);

    dialog.dispatchEvent(new Event('close'));
    expect(onclose).toHaveBeenCalledTimes(2);
  });
});
