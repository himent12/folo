// @vitest-environment happy-dom
import { tick } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import DisplayMenu from './DisplayMenu';
import { click, pressKey, q, useDatasetDom } from './testHelpers';

describe('DisplayMenu keyboard accessibility', () => {
  const env = useDatasetDom();

  it('closes on Escape from both the popover and the trigger button, returns focus, and stops propagation', async () => {
    const windowEsc = vi.fn();
    const onWinKey = (e: KeyboardEvent) => e.key === 'Escape' && windowEsc();
    window.addEventListener('keydown', onWinKey);
    env.onCleanup(() => window.removeEventListener('keydown', onWinKey));

    env.open(DisplayMenu, { boxes: true, density: 'm', onboxes: () => {}, ondensity: () => {} });
    const trigger = q<HTMLButtonElement>('button.trigger', env.target);

    for (const fromTrigger of [false, true]) {
      click(trigger);
      await tick();
      expect(trigger.getAttribute('aria-expanded')).toBe('true');
      const pop = q('.pop', env.target);
      expect(pop).not.toBeNull();
      if (fromTrigger) trigger.focus();
      pressKey(fromTrigger ? trigger : pop, 'Escape');
      expect([trigger.getAttribute('aria-expanded'), document.activeElement === trigger, windowEsc.mock.calls.length]).toEqual(['false', true, 0]);
    }
  });
});
