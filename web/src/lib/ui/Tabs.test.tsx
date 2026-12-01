// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import Tabs from './Tabs';
import { fireKey, mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('Tabs', () => {
  it('keeps the first tab tabbable and advances from the focused tab button when value matches no tab', () => {
    const val = signal('missing');
    const { target } = mountUi(() => (
      <Tabs label="Views" bind:value={val} tabs={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }, { value: 'c', label: 'C' }]} />
    ));
    const tabs = [...target.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
    expect(tabs.map((t) => t.tabIndex)).toEqual([0, -1, -1]);

    tabs[0]!.focus();
    fireKey(tabs[0]!, 'ArrowRight');
    flush();
    expect(val.get()).toBe('b');
    expect(document.activeElement).toBe(tabs[1]);
    expect(tabs.map((t) => t.tabIndex)).toEqual([-1, 0, -1]);

    val.set('missing');
    flush();
    tabs[0]!.focus();
    fireKey(tabs[0]!, 'ArrowLeft');
    flush();
    expect(val.get()).toBe('c');
    expect(document.activeElement).toBe(tabs[2]);
    expect(tabs.map((t) => t.tabIndex)).toEqual([-1, -1, 0]);

    val.set('missing');
    flush();
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(target.querySelector('[role="tablist"]')!, 'ArrowRight');
    flush();
    expect(val.get()).toBe('a');
  });

  it('ignores keyboard navigation safely when tabs is empty', () => {
    const val = signal('');
    const { target } = mountUi(() => <Tabs label="Empty" bind:value={val} tabs={[]} />);
    const ev = fireKey(target.querySelector('[role="tablist"]')!, 'ArrowRight');
    expect(ev.defaultPrevented).toBe(false);
    expect(val.get()).toBe('');
  });
});
