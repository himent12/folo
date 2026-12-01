// @vitest-environment happy-dom
// A run page's layout (design/UNIFIED.md §4 Run): completed header actions, phone/tablet/wide section order,
// CSS reading-order invariants, and queued run Config + Later expectations.
import { afterEach, describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { Dataset, Run as RunT } from '$lib/api/types';
import { pageCommandList } from '$lib/shell/pageCommands';
import Run from './Run';
import {
  btn,
  click,
  openRoute,
  q,
  qa,
  readSource,
  stubMatchMedia,
  teardownRoute,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

type Tier = 'wide' | 'tablet' | 'phone';

async function open(
  pick: (rs: RunT[]) => RunT,
  {
    change = {},
    tier = 'wide',
    nothing = false,
    ready = '#chart-map .legend',
    splits,
    classes,
  }: { change?: Partial<RunT>; tier?: Tier; nothing?: boolean; ready?: string; splits?: Partial<Dataset['splits']> | null; classes?: string[] } = {},
) {
  stubMatchMedia((mq) => (mq.includes('max-width: 767px') ? tier === 'phone' : mq.includes('max-width: 1023px') ? tier !== 'wide' : false));
  const api = new MockApi('normal', 0);
  const run = { ...pick(await api.runs()), ...change };
  const get = api.run.bind(api);
  api.run = (id, ...rest) => (id === run.id ? Promise.resolve(run) : get(id, ...rest));
  const datasets = api.datasets.bind(api);
  const mine = (d: Dataset) => d.id === run.config.dataset_id;
  if (splits === null) api.datasets = async () => (await datasets()).filter((d) => !mine(d));
  else if (splits) api.datasets = async () => (await datasets()).map((d) => (mine(d) ? { ...d, splits: splits as Dataset['splits'] } : d));
  else if (classes) api.datasets = async () => (await datasets()).map((d) => (mine(d) ? { ...d, classes } : d));
  if (nothing) {
    const metrics = api.runMetrics.bind(api);
    api.runMetrics = async (id, ...rest) => ({ ...(await metrics(id, ...rest)), epochs: (await metrics(id, ...rest)).epochs.map((e) => ({ ...e, val: { ...e.val, map50_95: 0 } })) });
  }
  const { target } = openRoute(`/runs/${run.id}`, () => <Run />, { api, syncHistory: false });
  await until(() => q(ready, target), ready);
  return { run, target };
}

const headerButtons = (t: HTMLElement) => qa('header .actions a, header .actions button', t).map((b) => b.textContent?.trim()).filter(Boolean);

describe('a completed run', () => {
  it('shows Open model as primary, Try in Playground beside Compare, clone action before Delete, and moves Playground to ⋯ when score is 0', async () => {
    const { run, target } = await open((rs) => rs.find((r) => r.status === 'completed' && r.model_id && (r.best?.map50_95 ?? 0) > 0)!);
    expect(target.textContent).not.toMatch(/Completed in/);
    const primary = q<HTMLAnchorElement>(`header a[href="#/models/${run.model_id}"]`, target);
    expect([primary?.textContent?.trim(), primary?.className.includes('primary')]).toEqual(['Open model', true]);
    expect(headerButtons(target)).toContain('Try in Playground');
    expect(headerButtons(target)).toContain('Compare');
    expect([q('.title-line h1', target)?.textContent?.trim(), q('.title-line .badge-slot', target)?.textContent?.includes('Completed'), q('#config .run-id', target)?.textContent]).toEqual([
      run.name, true, run.id,
    ]);
    expect(qa('.run-chart', target).map((p) => p.id)).toEqual(['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']);

    // Clone action before Delete in ⋯ menu and in page commands.
    click(q<HTMLButtonElement>('header .wide-only button[aria-label="More run actions"]', target)!);
    const items = qa<HTMLElement>('[role="menuitem"]');
    const labels = items.map((e) => e.textContent?.trim());
    const [cloneIdx, delIdx] = [labels.indexOf('New run like this'), labels.indexOf('Delete run')];
    expect(cloneIdx).toBeGreaterThanOrEqual(0);
    expect(cloneIdx).toBeLessThan(delIdx);
    expect(items[cloneIdx]!.getAttribute('href')).toBe(`#/runs/new?from=${run.id}`);
    expect(pageCommandList.items.some((cmd) => cmd.id === 'run-clone' && cmd.label === 'New run like this')).toBe(true);

    // Zero-detection completed run moves Try in Playground into ⋯ menu.
    const { target: t0 } = await open((rs) => rs.find((r) => r.status === 'completed' && r.model_id)!, { change: { best: { epoch: 1, map50_95: 0 } }, nothing: true });
    expect(headerButtons(t0)).toContain('Open model');
    expect(headerButtons(t0)).not.toContain('Try in Playground');
    click(q<HTMLButtonElement>('header button[aria-label="More run actions"]', t0)!);
    expect(qa('[role="menuitem"]').map((e) => e.textContent?.trim())).toContain('Try in Playground');
  });
});

describe('phone, tablet, and reading-order section layout', () => {
  it('places P/R and LR in phone section picker, stacks all sections on tablet, and keeps DOM in reading order without CSS order', async () => {
    const src = readSource('src/routes/Run.tsx');
    const css = src.slice(src.lastIndexOf('css`'));
    for (const rule of css.matchAll(/\[data-part='(\w+)'\]\s*\{([^}]*)\}/g)) {
      expect(rule[2], `[data-part=${rule[1]}]`).not.toMatch(/(^|[\s;])order\s*:|grid-(area|column|row-start)\s*:/);
    }
    expect(css).toMatch(/@media \(min-width: 1024px\) \{\s*\.detail \{\s*grid-template-columns: minmax\(0, 2fr\) minmax\(0, 1fr\);/);
    expect(css).not.toMatch(/grid-auto-flow/);

    // Phone layout.
    const { target: tP } = await open((rs) => rs.find((r) => r.status === 'completed')!, { tier: 'phone' });
    const tabs = qa('.phone-pick [role=tab]', tP).map((t) => t.textContent?.trim());
    expect(tabs.slice(0, 4)).toEqual(['P / R', 'LR', 'Samples', 'Classes']);
    expect(tabs).toContain('Logs');
    expect(tabs).toContain('Config');
    expect(qa('.metrics .run-chart', tP).map((p) => p.id)).toEqual(['chart-map', 'chart-loss']);
    expect([Boolean(q('[data-part="pr"] #chart-pr', tP)), Boolean(q('[data-part="lr"] #chart-lr', tP)), q('.detail', tP)?.getAttribute('data-show')]).toEqual([true, true, 'samples']);
    click(btn(tP, 'P / R', '.phone-pick [role=tab]'));
    expect(q('.detail', tP)?.getAttribute('data-show')).toBe('pr');

    // Tablet layout.
    const { target: tT } = await open((rs) => rs.find((r) => r.status === 'completed')!, { tier: 'tablet' });
    const detail = q('.detail', tT)!;
    expect([detail.getAttribute('role'), detail.getAttribute('aria-labelledby')]).toEqual([null, null]);
    expect(qa('[data-part]', detail).map((p) => p.getAttribute('data-part'))).toEqual(['samples', 'classes', 'logs', 'config']);
    expect(qa('.metrics .run-chart', tT).map((p) => p.id)).toEqual(['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']);
  });

  it.each(['wide', 'tablet', 'phone'] as const)('keeps reading order on %s for local and cloud runs', async (tier) => {
    const READ = ['samples', 'classes', 'logs', 'cloud', 'config'];
    for (const cloud of [false, true]) {
      const { target } = await open((rs) => rs.find((r) => (cloud ? !!r.cloud : !r.cloud) && r.status === 'completed')!, { tier });
      if (cloud) await until(() => q('[data-part="cloud"]', target), 'cloud panel');
      const seen = qa('.detail > [data-part]', target).map((p) => p.getAttribute('data-part'));
      expect(seen, `${cloud ? 'cloud' : 'local'} run`).toEqual([...(tier === 'phone' ? ['pr', 'lr'] : []), ...READ.filter((p) => cloud || p !== 'cloud')]);
      if (tier === 'phone') expect(qa('.phone-pick [role=tab]', target).map((t) => t.id.replace('run-sec-', ''))).toEqual(seen);
      for (const id of ['per-class', 'config']) {
        const region = q(`.detail section#${id}`, target)!;
        expect(document.getElementById(region.getAttribute('aria-labelledby')!)?.textContent).toBeTruthy();
      }
    }
  });
});

describe('a queued run', () => {
  it('shows run id in Config, accurate sample predictions wording, and singular/plural class counts', async () => {
    const { run, target } = await open((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { ready: '.waiting #config' });
    expect(q('.waiting #config .run-id', target)?.textContent).toBe(run.id);

    const samplesLine = async (splits: Partial<Dataset['splits']> | null) => {
      const { target: t } = await open((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { ready: '.waiting #later', splits });
      return until(() => qa('#later li', t).map((li) => li.textContent ?? '').find((x) => x.includes('Predictions') && x.includes('up to 16')), 'samples line');
    };
    expect(await samplesLine({ train: 10, val: 2, test: 0 })).toContain('Predictions on up to 16 validation images after every epoch');
    expect(await samplesLine({ train: 10 })).not.toContain('validation');
    expect(await samplesLine(null)).not.toContain('validation');

    const perClassLine = async (classes: string[]) => {
      const { target: t } = await open((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { ready: '.waiting #later', classes });
      return until(() => {
        const text = qa('#later li', t).find((l) => q('.l-name', l)?.textContent === 'Per class')?.querySelector('.l-what')?.textContent ?? '';
        return text.includes('AP for') ? text : null;
      }, 'per-class line');
    };
    expect(await perClassLine(['pill'])).toBe('AP for its one class');
    expect(await perClassLine(['pill', 'capsule'])).toBe('AP for each of 2 classes');
  });
});
