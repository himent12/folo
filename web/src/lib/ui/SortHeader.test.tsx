// @vitest-environment happy-dom
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import SortHeader from './SortHeader';
import { hostEl, mountUi, teardownUi } from './testHelpers.testing';

afterEach(teardownUi);

describe('SortHeader', () => {
  it('marks the sorted column with aria-sort, leaves it off the others, and sorts from its button', () => {
    const onsort = vi.fn();
    const sorted = mountUi(() => <SortHeader label="mAP50-95" dir="desc" onsort={onsort} align="right" />, hostEl('tr')).target.querySelector('th')!;
    expect(sorted.getAttribute('aria-sort')).toBe('descending');
    sorted.querySelector('button')!.click();
    flush();
    expect(onsort).toHaveBeenCalledOnce();
    const unsorted = mountUi(() => <SortHeader label="Model" dir={null} onsort={() => {}} />, hostEl('tr')).target.querySelector('th')!;
    expect(unsorted.hasAttribute('aria-sort')).toBe(false);
  });
});
