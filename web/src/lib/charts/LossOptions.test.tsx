// @vitest-environment happy-dom
import { flush as flushSync, tick } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import LossOptions, { type LossOptionsProps } from './LossOptions';
import { createChartEnv, sendKey } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => env.teardown());

const mountLO = (props: LossOptionsProps) => env.mount(() => <LossOptions {...props} />);
const choose = (root: ParentNode, value: string) => {
  const input = root.querySelector<HTMLInputElement>(`input[value="${value}"]`)!;
  input.checked = true;
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
};

describe('LossOptions', () => {
  it('opens on the chosen smoothing, applies a choice, and closes on Escape back to its button', async () => {
    const { target } = mountLO({ smoothing: '0.9', scale: 'log' });
    const button = target.querySelector<HTMLButtonElement>('button.trigger')!;
    expect(button.getAttribute('aria-expanded')).toBe('false');
    button.click();
    flushSync();
    await tick();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    const checked = target.querySelector<HTMLInputElement>('input:checked')!;
    expect(document.activeElement).toBe(checked);
    expect(checked.value).toBe('0.9');
    expect(target.querySelectorAll('fieldset').length).toBe(2);

    choose(target, 'lin');
    expect(button.textContent).toContain('EMA 0.9 · Linear');

    sendKey(target.querySelector('[role="dialog"]')!, 'Escape');
    expect(target.querySelector('[role="dialog"]')).toBeNull();
    expect(document.activeElement).toBe(button);

    button.click();
    flushSync();
    await tick();
    button.focus();
    sendKey(button, 'Escape');
    expect(target.querySelector('[role="dialog"]')).toBeNull();
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(button);
  });

  it('disables Log scale and displays Linear with an inline explanation when logDisabled is true', async () => {
    const { target } = mountLO({ smoothing: '0.98', scale: 'log', logDisabled: true });
    const button = target.querySelector<HTMLButtonElement>('button.trigger')!;
    expect(button.textContent).toContain('EMA 0.98 · Linear');
    button.click();
    flushSync();
    await tick();
    expect(target.querySelector<HTMLInputElement>('input[value="log"]')!.disabled).toBe(true);
    expect(target.querySelector<HTMLInputElement>('input[value="lin"]')!.checked).toBe(true);
    expect(target.querySelector('.scale-note')?.textContent).toContain('positive values');
  });

  it('shows logNote under Y scale when partial non-positive values are omitted', async () => {
    const { target } = mountLO({ smoothing: '0', scale: 'log', logNote: 'Values ≤ 0 are omitted on a log scale.' });
    target.querySelector<HTMLButtonElement>('button.trigger')!.click();
    flushSync();
    await tick();
    expect(target.querySelector('.scale-note')?.textContent).toBe('Values ≤ 0 are omitted on a log scale.');
  });

  describe('on phones', () => {
    const origWidth = window.innerWidth;
    const setWidth = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });

    it('is the shared modal sheet: one dismiss (Close), radio marks, Tab stays inside, choices apply at once, focus returns', async () => {
      if (!HTMLDialogElement.prototype.showModal) env.patchProp(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; } });
      if (!HTMLDialogElement.prototype.close) env.patchProp(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); } });
      setWidth(390);
      env.defer(() => setWidth(origWidth));
      const { target } = mountLO({ smoothing: '0.9', scale: 'log' });
      const button = target.querySelector<HTMLButtonElement>('button.trigger')!;
      button.focus();
      button.click();
      flushSync();
      await tick();

      const dialog = document.querySelector<HTMLDialogElement>('dialog')!;
      expect(dialog.open).toBe(true);
      expect(target.querySelector('div[role="dialog"]')).toBeNull();
      const done = dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!;
      expect(done).not.toBeNull();
      const checked = dialog.querySelector<HTMLInputElement>('input:checked')!;
      expect(document.activeElement).toBe(checked);

      checked.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: done }));
      flushSync();
      expect(dialog.open).toBe(true);

      choose(dialog, 'lin');
      expect(button.textContent).toContain('EMA 0.9 · Linear');
      done.click();
      flushSync();
      expect(dialog.open).toBe(false);
      expect(button.getAttribute('aria-expanded')).toBe('false');
      expect(document.activeElement).toBe(button);
    });
  });
});
