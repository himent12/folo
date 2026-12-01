// @vitest-environment happy-dom
import { flush as flushSync, tick } from 'fw';
import { describe, expect, it } from 'vitest';
import StatsTab from './StatsTab';
import { captureDownloads, click, q, qa, radio, useDatasetDom } from './testHelpers';

describe('StatsTab', () => {
  const env = useDatasetDom();

  async function loadShapesHard() {
    const dataset = await env.api.dataset('ds_shapes_hard');
    const counts = (await env.api.datasetIssues('ds_shapes_hard', { limit: 1 })).counts;
    return { dataset, counts };
  }

  it('opens check issues under one finding at a time, omits repeated KPI counts, and hides Health when clean', async () => {
    const { dataset, counts } = await loadShapesHard();
    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, onclass: () => {} });

    expect(q('#ds-check', env.target)).toBeNull();
    const shows = qa<HTMLButtonElement>('button.haction', env.target);
    expect(shows).toHaveLength(3);
    click(shows[1]!);
    const ev = q(`#${shows[1]!.getAttribute('aria-controls')}`, env.target);
    expect([shows[1]!.getAttribute('aria-expanded'), ev?.matches('li.evidence'), ev?.previousElementSibling?.classList.contains('warning'), ev?.querySelector('[role="radio"]')]).toEqual(['true', true, true, null]);

    click(shows[0]!);
    expect([qa('.evidence', env.target).length, shows[1]!.getAttribute('aria-expanded')]).toEqual([1, 'false']);
    await tick();

    // KPI strip swaps out empty/broken tiles when Health lists them, and keeps zero tiles otherwise.
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Boxes per image', 'Classes']);
    expect(q('.kpis', env.target).textContent).not.toMatch(/\b42\b|0\.8%|broken/);

    env.open(StatsTab, { dataset, stats: { ...dataset.stats!, broken_labels: 0, empty_images: 0 }, onclass: () => {} });
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Empty images', 'Broken labels']);

    const clean = { ...dataset.stats!, broken_labels: 0, empty_images: 0, class_counts: dataset.stats!.class_counts.map(() => 1000), box_size_hist: { edges: [0, 0.05, 1], counts: [0, 6000] } };
    env.open(StatsTab, { dataset, stats: clean, onclass: () => {} });
    expect([q('#ds-health', env.target), !!q('.kpis', env.target)]).toEqual([null, true]);
  });

  it('switches Health summary heading when opened, highlights active class bar with Clear pill, exports CSV/JSON, and toggles CLI', async () => {
    const { dataset, counts } = await loadShapesHard();
    let cleared = 0;
    const dl = captureDownloads(env);

    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, activeClass: 1, activeSplit: 'val', onclass: () => {}, onclearclass: () => void cleared++ });

    const summary = q('#ds-health summary', env.target);
    expect(qa('.h-sev', summary).length).toBeGreaterThan(0);
    expect(q('.h-count', summary)).toBeNull();
    const details = q<HTMLDetailsElement>('#ds-health details', env.target);
    details.open = true;
    details.dispatchEvent(new Event('toggle'));
    flushSync();
    expect([q('.h-count', summary)?.textContent, qa('.h-sev', summary).length]).toEqual([`${qa('.hitems > li', env.target).length} findings`, 0]);

    const activeBars = qa<HTMLButtonElement>('#ds-balance .bars button[aria-current="true"]', env.target);
    expect([activeBars.length, activeBars[0]!.classList.contains('active'), activeBars[0]!.querySelector('.cname')?.textContent]).toEqual([1, true, dataset.classes[1]]);
    const clearBtn = q<HTMLButtonElement>('#ds-balance button.clear-cls', env.target);
    expect(clearBtn.textContent).toContain('Clear filter');
    click(clearBtn);
    expect(cleared).toBe(1);

    click(q<HTMLButtonElement>('[data-dataset-report-export="csv"]', env.target));
    click(q<HTMLButtonElement>('[data-dataset-report-export="json"]', env.target));
    expect([dl.clickSpy.mock.calls.length, dl.raw.length]).toEqual([2, 2]);

    const cliToggle = q<HTMLButtonElement>('[data-stats-curate-toggle]', env.target);
    expect(cliToggle.getAttribute('aria-expanded')).toBe('false');
    click(cliToggle);
    expect(cliToggle.getAttribute('aria-expanded')).toBe('true');
    click(radio('Convert', q('[data-dataset-curate-cli]', env.target))!);
    const cmd = q('[data-dataset-curate-cli] pre.line', env.target)?.textContent;
    expect(cmd).toContain('folo dataset convert');
    expect(cmd).toContain('--to coco');
  });
});
