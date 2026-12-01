// @vitest-environment happy-dom
import { flush } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import InfoButton, { type InfoButtonProps } from './InfoButton';
import { fireKey, firePointer, hostEl, makeRect, mountUi, onTeardown, stubDescriptor, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

function setup(props: Partial<InfoButtonProps>) {
  const { target } = mountUi(() => <InfoButton label="What the loss terms mean" {...props} />);
  return { target, button: target.querySelector<HTMLButtonElement>('button')! };
}

describe('InfoButton', () => {
  it('opens by tap, click, Enter or Space (a click), with aria-expanded and aria-controls', () => {
    const { target, button } = setup({ text: 'Box: how far predicted boxes are from the true ones.' });
    const pop = document.getElementById(button.getAttribute('aria-controls')!)!;
    expect(button.getAttribute('aria-label')).toBe('What the loss terms mean');
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(pop.textContent).toContain('how far predicted boxes');
    expect(target.contains(pop)).toBe(true);
    firePointer(button, 'pointerdown');
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(pop.classList.contains('open')).toBe(true);
    firePointer(button, 'pointerdown');
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('false');
  });

  it('closes on Escape (focus stays on the button) and on a tap outside', () => {
    const { button } = setup({ text: 'Size = √(box area ÷ image area).' });
    button.focus();
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape');
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(button);
    button.click();
    flush();
    firePointer(document.body, 'pointerdown');
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('false');
  });

  it('stays on screen when its fold opens: placed again, scrolling within the room it has', () => {
    const { button } = setup({ text: 'Loss: how wrong the model is.', how: 'A long method.' });
    const pop = document.getElementById(button.getAttribute('aria-controls')!)!;
    stubDescriptor(window, 'innerHeight', { value: 600 });
    let natural = 120;
    button.getBoundingClientRect = () => makeRect({ x: 300, y: 400, width: 24, height: 24 });
    pop.getBoundingClientRect = () => makeRect({ x: 0, y: 0, width: 320, height: pop.style.maxHeight ? parseFloat(pop.style.maxHeight) : natural });
    flush();
    button.click();
    flush();
    const y = () => Number(pop.style.translate.split(' ')[1]!.replace('px', ''));
    expect(y()).toBeGreaterThanOrEqual(424);
    expect(pop.style.maxHeight).toBe('');
    natural = 500;
    const fold = pop.querySelector('details')!;
    fold.open = true;
    fold.dispatchEvent(new Event('toggle'));
    const height = parseFloat(pop.style.maxHeight);
    expect(height).toBeLessThan(500);
    expect(y()).toBeGreaterThanOrEqual(0);
    expect(y() + height).toBeLessThanOrEqual(600);
    expect(y() + height).toBeLessThanOrEqual(400);
  });

  it('drives an inline disclosure the page renders (Model’s metric help)', () => {
    const region = hostEl('dl');
    region.id = 'metric-help';
    const { target, button } = setup({ label: 'What these metrics mean', controls: 'metric-help' });
    expect(button.getAttribute('aria-controls')).toBe('metric-help');
    expect(target.querySelector('[popover], .info-pop')).toBeNull();
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    firePointer(region, 'pointerdown');
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    fireKey(document, 'Escape');
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('false');
  });

  it("opens with its detail folded under How it's computed", () => {
    const { target, button } = setup({ text: 'A short line.', how: 'Size = √(box area ÷ image area).' });
    button.click();
    flush();
    const fold = target.querySelector<HTMLDetailsElement>('details.info-how')!;
    expect(fold.open).toBe(false);
    expect(fold.textContent).toContain('Size = √(box area');
  });

  it('ignores Escape and pointerdown while an unrelated modal dialog is open above it', () => {
    const { button } = setup({ text: 'Background help.' });
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');

    const dialog = hostEl('dialog');
    dialog.open = true;
    const inner = hostEl('button', dialog);
    let dialogSawEsc = false;
    const onDialogKey = (e: KeyboardEvent) => { if (e.key === 'Escape') dialogSawEsc = true; };
    dialog.addEventListener('keydown', onDialogKey);
    onTeardown(() => dialog.removeEventListener('keydown', onDialogKey));

    firePointer(inner, 'pointerdown');
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');

    fireKey(inner, 'Escape');
    flush();
    expect(dialogSawEsc).toBe(true);
    expect(button.getAttribute('aria-expanded')).toBe('true');
  });
});
