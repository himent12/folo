// @vitest-environment happy-dom
// Separate file so `window.matchMedia` is stubbed before `fw` MediaQuery caches the phone MediaQueryList.
import { flush } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { InfoPanel, mountUi, stubDescriptor, stubMatchMedia, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('InfoButton', () => {
  it('keeps a chart’s open definition on screen across the phone breakpoint, in place or in its popover', () => {
    const shown = new WeakSet<Element>();
    const realMatches = Element.prototype.matches;
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'showPopover', { value(this: HTMLElement) { shown.add(this); }, writable: true });
    stubDescriptor(HTMLElement.prototype as unknown as Record<string, unknown>, 'hidePopover', { value(this: HTMLElement) { shown.delete(this); }, writable: true });
    stubDescriptor(Element.prototype, 'matches', {
      value(this: Element, q: string) { return q === ':popover-open' ? shown.has(this) : realMatches.call(this, q); },
      writable: true,
    });
    let phone = true;
    const mm = stubMatchMedia((q) => q.includes('max-width: 767px') && phone);
    const resize = (toPhone: boolean) => { phone = toPhone; mm.notify(); };

    const { target } = mountUi(() => <InfoPanel />);
    const button = target.querySelector<HTMLButtonElement>('button.info-btn')!;
    button.click();
    flush();
    const region = document.getElementById(button.getAttribute('aria-controls')!)!;
    expect(region.classList.contains('info-region')).toBe(true);
    expect(region.hidden).toBe(false);

    resize(false);
    const pop = target.querySelector<HTMLElement>('.info-pop')!;
    expect(pop).not.toBeNull();
    expect(button.getAttribute('aria-controls')).toBe(pop.id);
    expect(shown.has(pop)).toBe(true);
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(region.hidden).toBe(true);

    resize(true);
    expect(target.querySelector('.info-pop')).toBeNull();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(region.hidden).toBe(false);
    expect(region.textContent).toContain('Size = √(box area');
  });
});
