// @vitest-environment happy-dom
// Separate file so `window.matchMedia` is stubbed before `fw` MediaQuery caches the phone MediaQueryList.
import { flush } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { InfoPanel, mountUi, stubMatchMedia, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('InfoButton', () => {
  it('over a chart on a phone, opens in place under the panel heading, not over the plot', () => {
    stubMatchMedia((q) => q.includes('max-width: 767px'));
    const { target } = mountUi(() => <InfoPanel />);
    const button = target.querySelector<HTMLButtonElement>('button.info-btn')!;
    const region = document.getElementById(button.getAttribute('aria-controls')!)!;
    expect(region.classList.contains('info-region')).toBe(true);
    expect(region.previousElementSibling?.tagName).toBe('HEADER');
    expect(target.querySelector('.info-pop')).toBeNull();
    expect(region.hidden).toBe(true);
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(region.hidden).toBe(false);
    expect(region.textContent).toContain('Size = √(box area');
    button.click();
    flush();
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(region.hidden).toBe(true);
  });
});
