// @vitest-environment happy-dom
// x2-newcomer-2: on an empty server Runs, Models, and Playground offer Add dataset until a dataset exists,
// and Runs/Overview header actions switch dynamically when datasets are added or deleted.
import { afterEach, describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { Dataset } from '$lib/api/types';
import { datasetsChanged } from './datasets/changes';
import Models from './Models';
import Overview from './Overview';
import Playground from './Playground';
import Runs from './Runs';
import { deferred, openRoute, q, qa, settle, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

const PAGES: [string, () => JSX.Element, string][] = [
  ['Runs', () => <Runs />, '/runs'],
  ['Models', () => <Models />, '/models'],
  ['Playground', () => <Playground />, '/playground'],
];

const waitAction = (t: HTMLElement, match?: string) =>
  until(() => {
    const el = q<HTMLAnchorElement>('.empty .actions a', t);
    return el && (!match || el.textContent?.includes(match)) ? el : null;
  }, match ?? 'empty action');

describe('the first step on an empty server', () => {
  it.each(PAGES)('%s: asks for Add dataset when empty, New run with a dataset, and reacts to late/cross-tab dataset updates', async (_name, renderPage, path) => {
    const [one] = await new MockApi('normal', 0).datasets();

    // Empty server -> Add dataset.
    const { target: tEmpty } = openRoute(path, renderPage, { api: 'empty' });
    const addLink = await waitAction(tEmpty, 'Add dataset');
    expect(addLink.getAttribute('href')).toBe('#/datasets?add=folder');
    expect(tEmpty.textContent).toContain('dataset first');

    // Dataset present -> New run.
    const apiOne = new MockApi('empty', 0);
    const asked = deferred();
    apiOne.datasets = async () => (asked.resolve(), [one!]);
    const { target: tOne } = openRoute(path, renderPage, { api: apiOne });
    await asked.promise;
    await settle();
    const newRun = await waitAction(tOne);
    expect([newRun.textContent?.includes('New run'), newRun.getAttribute('href')]).toEqual([true, '#/runs/new']);

    // Datasets answering last still switch fallback New run -> Add dataset.
    const apiLate = new MockApi('empty', 0);
    const late = deferred<Dataset[]>();
    apiLate.datasets = () => late.promise;
    const { target: tLate } = openRoute(path, renderPage, { api: apiLate });
    expect((await waitAction(tLate)).textContent).toContain('New run');
    late.resolve([]);
    await settle();
    expect((await waitAction(tLate, 'Add dataset')).getAttribute('href')).toBe('#/datasets?add=folder');

    // First dataset added in this tab or another tab turns Add dataset -> New run.
    for (const how of ['tab', 'visibility'] as const) {
      const apiFlip = new MockApi('empty', 0);
      let list: Dataset[] = [];
      apiFlip.datasets = async () => list;
      const { target: tFlip } = openRoute(path, renderPage, { api: apiFlip });
      await waitAction(tFlip, 'Add dataset');
      list = [one!];
      if (how === 'visibility') document.dispatchEvent(new Event('visibilitychange'));
      else datasetsChanged();
      expect((await waitAction(tFlip, 'New run')).getAttribute('href')).toBe('#/runs/new');
    }

    // Tab shown again while first empty read is still in flight still turns Add dataset -> New run.
    const apiRace = new MockApi('empty', 0);
    const early: ((v: Dataset[]) => void)[] = [];
    let added = false;
    apiRace.datasets = () => (added ? Promise.resolve([one!]) : new Promise<Dataset[]>((r) => early.push(r)));
    const { target: tRace } = openRoute(path, renderPage, { api: apiRace });
    await until(() => early.length > 0, 'datasets requested');
    added = true;
    document.dispatchEvent(new Event('visibilitychange'));
    for (const answer of early) answer([]);
    await settle();
    const afterRace = await waitAction(tRace, 'New run');
    await settle();
    expect([afterRace.textContent?.includes('New run'), q('a[href="#/datasets?add=folder"]', tRace), afterRace.getAttribute('href')]).toEqual([true, null, '#/runs/new']);
  });
});

describe('the header action with runs but no dataset', () => {
  const HEADER_PAGES: [string, () => JSX.Element, string][] = [
    ['Runs', () => <Runs />, '/runs'],
    ['Overview', () => <Overview />, '/'],
  ];

  it.each(HEADER_PAGES)('%s: shows Add dataset with no datasets and flips header on cross-tab add/delete', async (_name, renderPage, path) => {
    const [one] = await new MockApi('normal', 0).datasets();

    const api0 = new MockApi('normal', 0);
    api0.datasets = async () => [];
    const { target: t0 } = openRoute(path, renderPage, { api: api0 });
    await until(() => q('a[href="#/datasets?add=folder"]', t0), 'Add dataset');
    expect(q('a[href="#/runs/new"]', t0)).toBeNull();

    for (const deleting of [true, false]) {
      const api = new MockApi('normal', 0);
      let list: Dataset[] = deleting ? [one!] : [];
      const asked = deferred();
      api.datasets = async () => (asked.resolve(), list);
      const { target } = openRoute(path, renderPage, { api });
      await asked.promise;
      await settle();
      const waitHeader = (want: string) =>
        until(() => {
          const hrefs = qa('header .actions a', target).map((a) => a.getAttribute('href'));
          return hrefs.includes(want) ? hrefs : null;
        }, want);
      await waitHeader(deleting ? '#/runs/new' : '#/datasets?add=folder');
      list = deleting ? [] : [one!];
      document.dispatchEvent(new Event('visibilitychange'));
      const after = await waitHeader(deleting ? '#/datasets?add=folder' : '#/runs/new');
      expect(after).not.toContain(deleting ? '#/runs/new' : '#/datasets?add=folder');
    }
  });
});
