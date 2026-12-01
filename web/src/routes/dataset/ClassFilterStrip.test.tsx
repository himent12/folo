// @vitest-environment happy-dom
import { signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import ClassFilterStrip, { rankedClassChips } from './ClassFilterStrip';
import { click, q, qa, useDatasetDom } from './testHelpers';

describe('ClassFilterStrip', () => {
  const env = useDatasetDom();

  it('ranks classes by descending box count, truncates to limit, and pins an active tail class', () => {
    const classes = ['a', 'b', 'c', 'd', 'e'];
    const counts = [10, 50, 0, 50, 2];

    const collapsed = rankedClassChips(classes, counts, undefined, false, 3);
    expect([collapsed.visible.map((c) => c.cls), collapsed.hiddenCount, collapsed.totalBoxes, collapsed.visible[0]!.pctOfMax]).toEqual([[1, 3, 0], 2, 112, 100]);

    const pinned = rankedClassChips(classes, counts, 2, false, 3);
    expect([pinned.visible.map((c) => c.cls), pinned.hiddenCount, pinned.visible[3]!.pctOfMax]).toEqual([[1, 3, 0, 2], 1, 0]);

    const expanded = rankedClassChips(classes, counts, 2, true, 3);
    expect([expanded.visible.map((c) => c.cls), expanded.hiddenCount]).toEqual([[1, 3, 0, 4, 2], 0]);
  });

  it('toggles class selection on click and expands/collapses overflow classes', () => {
    const active = signal<number | undefined>(undefined);
    const onchange = vi.fn((c: number | undefined) => active.set(c));
    env.mount(() => <ClassFilterStrip classes={['circle', 'square', 'triangle', 'star']} counts={[40, 120, 0, 15]} value={active.get()} onchange={onchange} limit={2} />);

    expect(q('.class-strip', env.target).hasAttribute('data-scrolls')).toBe(true);
    const chips = () => qa<HTMLButtonElement>('button.chip', env.target);
    expect(chips().map((b) => b.querySelector('.cname')?.textContent)).toEqual(['square', 'circle']);
    expect([chips()[0]!.hasAttribute('aria-label'), chips()[0]!.textContent]).toEqual([false, expect.stringMatching(/square.*120.*boxes/s)]);

    click(chips()[0]!);
    expect([onchange.mock.calls.at(-1)?.[0], chips()[0]!.getAttribute('aria-pressed'), chips()[0]!.classList.contains('active')]).toEqual([1, 'true', true]);

    click(chips()[0]!);
    expect([onchange.mock.calls.at(-1)?.[0], chips()[0]!.getAttribute('aria-pressed')]).toEqual([undefined, 'false']);

    const more = q<HTMLButtonElement>('button.more-btn', env.target);
    expect(more.textContent?.trim()).toBe('+2 more');
    click(more);
    expect(chips().map((b) => b.querySelector('.cname')?.textContent)).toEqual(['square', 'circle', 'star', 'triangle']);
    expect([chips()[3]!.classList.contains('absent'), more.textContent?.trim()]).toEqual([true, 'Show fewer']);
  });
});
