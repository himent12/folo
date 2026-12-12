// @vitest-environment happy-dom
// The Datasets list: missing folders, header image counts, cache/recheck behavior, sorting (desktop & phone),
// capability gating, URL ?add= dialogs, pending generation polling, and progressive card rendering.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { LABEL_FEATURE } from '$lib/label';
import { parse, router } from '$lib/router';
import Dataset from './Dataset';
import Datasets from './Datasets';
import { datasetsChanged, generationEnded, generationStarted, pendingGeneration } from './datasets/changes';
import {
  btn,
  chooseOpt,
  click,
  deferred,
  onTeardown,
  openRoute,
  q,
  qa,
  resetSubcase,
  setupHub,
  stubDialogEnv,
  stubMatchMedia,
  teardownRoute,
  tickFake,
  until,
} from './routeTestHarness.testing';

let api: MockApi;

beforeEach(() => {
  stubDialogEnv();
  api = setupHub('normal');
  const read = api.dataset.bind(api);
  vi.spyOn(api, 'dataset').mockImplementation((id: string) =>
    id === 'ds_shapes' ? Promise.reject(new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone: 'D:/data/shapes' does not exist")) : read(id),
  );
});
afterEach(teardownRoute);

const openDatasets = (path = '/datasets', customApi?: MockApi) => openRoute(path, () => <Datasets />, { api: customApi });
const openDataset = (path: string, customApi?: MockApi) => openRoute(path, () => <Dataset />, { api: customApi });

describe('a dataset whose folder is missing', () => {
  it('marks missing folders, excludes stale images from header total, caches checks until visibility/Retry, and removes from detail page', async () => {
    const all = await hub.api.datasets();
    const images = (d: (typeof all)[number]) => d.splits.train + d.splits.val + d.splits.test;
    const want = all.filter((d) => d.id !== 'ds_shapes').reduce((a, d) => a + images(d), 0).toLocaleString('en-US');
    expect(want).not.toBe(all.reduce((a, d) => a + images(d), 0).toLocaleString('en-US'));

    const read = vi.mocked(hub.api.dataset);
    const issues = vi.spyOn(hub.api, 'datasetIssues');
    const asked = () => read.mock.calls.filter(([id]) => id === 'ds_shapes').length;

    const { target } = openDatasets();
    await until(() => q('.card[data-name="shapes"]', target)?.textContent?.includes('Folder missing'), 'shapes row');
    const shapes = all.find((d) => d.id === 'ds_shapes')!;
    expect([
      q('.card[data-name="shapes"]', target)!.textContent?.includes('Folder missing'),
      q('.card[data-name="fasteners"]', target)!.textContent?.includes('Folder missing'),
      target.textContent?.includes(`${all.length} datasets · ${want} images`),
      q('.card[data-name="shapes"] .facts', target)!.textContent?.includes(`${images(shapes).toLocaleString('en-US')} images (last known) ·`),
      q('.card[data-name="fasteners"] .facts', target)!.textContent?.includes('last known'),
      asked(),
    ]).toEqual([true, false, true, true, false, 1]);

    // Revisiting detail page and list reuses cache (no extra dataset/issues calls) until visibilitychange or Retry.
    const { target: tPage } = openDataset('/datasets/ds_shapes');
    await until(() => q('h1', tPage)?.textContent === 'shapes' && tPage.textContent?.includes('Put it back and press Retry'), 'detail page');
    expect(tPage.textContent).toContain('Folder missing');
    const { target: t2 } = openDatasets();
    await until(() => q('.card[data-name="shapes"]', t2)?.textContent?.includes('Folder missing'), 'mark again');
    expect([asked(), issues.mock.calls.filter(([id]) => id === 'ds_shapes').length]).toEqual([1, 0]);

    document.dispatchEvent(new Event('visibilitychange'));
    await until(() => asked() === 2, 'rechecked on visibilitychange');

    const { target: tRetry } = openDataset('/datasets/ds_shapes');
    const retry = await until(() => qa<HTMLButtonElement>('button', tRetry).find((b) => b.textContent?.trim() === 'Retry'), 'Retry');
    expect(asked()).toBe(2);
    retry.click();
    await until(() => asked() === 3, 'rechecked on Retry');
    await until(() => tRetry.textContent?.includes('Folder missing'), 'error back');

    // Remove from FOLO redirects to /datasets with files: false.
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const del = vi.spyOn(hub.api, 'deleteDataset');
    click(btn(tRetry, 'Remove from FOLO'));
    click(await until(() => qa<HTMLButtonElement>('dialog[open] button').find((b) => b.textContent?.trim() === 'Remove from FOLO'), 'confirmation'));
    await until(() => go.mock.calls.length > 0, 'redirect');
    expect(go).toHaveBeenCalledWith('/datasets', { replace: true });
    expect(del).toHaveBeenCalledWith('ds_shapes', { files: false });
  });
});

describe('the Datasets list: refresh, sort, gating, ?add= dialogs, generation polling, and progressive loading', () => {
  it('refreshes on datasetsChanged/visibility, sorts deterministically on desktop & phone, gates labeling, and handles ?add= dialogs', async () => {
    const list = vi.spyOn(hub.api, 'datasets');
    const { target } = openDatasets();
    await until(() => q('.card[data-name="fasteners"]', target), 'rows');
    const calls = list.mock.calls.length;
    datasetsChanged();
    await until(() => list.mock.calls.length === calls + 1, 'datasetsChanged');
    document.dispatchEvent(new Event('visibilitychange'));
    await until(() => list.mock.calls.length === calls + 2, 'visibilitychange');

    // Deterministic sort on desktop and phone.
    const sortApi = new MockApi('normal', 0);
    const baseDetail = await sortApi.dataset((await sortApi.datasets())[0]!.id);
    const fixtures = [
      { ...baseDetail, id: 'ds_b', name: 'beta', splits: { train: 100, val: 0, test: 0 }, classes: ['a', 'b'], stats: { ...baseDetail.stats!, boxes: 100 } },
      { ...baseDetail, id: 'ds_a2', name: 'Alpha', splits: { train: 50, val: 0, test: 0 }, classes: ['a', 'b', 'c', 'd'], stats: { ...baseDetail.stats!, boxes: 500 } },
      { ...baseDetail, id: 'ds_a1', name: 'alpha', splits: { train: 50, val: 0, test: 0 }, classes: ['a', 'b'], stats: { ...baseDetail.stats!, boxes: 500 } },
      { ...baseDetail, id: 'ds_miss', name: 'missing', splits: { train: 999, val: 0, test: 0 }, classes: ['a', 'b', 'c'], stats: undefined },
    ];
    vi.spyOn(sortApi, 'datasets').mockResolvedValue(fixtures);
    vi.spyOn(sortApi, 'dataset').mockImplementation((id: string) =>
      id === 'ds_miss' ? Promise.reject(new ApiError(404, 'path_not_found', 'missing')) : Promise.resolve(fixtures.find((d) => d.id === id)!),
    );
    const expected: [string | null, string[]][] = [
      [null, ['ds_a1', 'ds_a2', 'ds_b', 'ds_miss']],
      ['images', ['ds_b', 'ds_a1', 'ds_a2', 'ds_miss']],
      ['boxes', ['ds_a1', 'ds_a2', 'ds_b', 'ds_miss']],
      ['classes', ['ds_a2', 'ds_miss', 'ds_a1', 'ds_b']],
    ];
    const cardIds = (t: HTMLElement) => qa<HTMLElement>('.cards .card', t).map((el) => el.dataset.id);
    const phoneIds = (t: HTMLElement) => qa<HTMLAnchorElement>('.phone-list .m-row > a', t).map((el) => el.getAttribute('href')?.replace('#/datasets/', ''));
    const { target: tDesk } = openDatasets('/datasets', sortApi);
    await until(() => q('.card[data-name="missing"]', tDesk)?.textContent?.includes('Folder missing'), 'cards');
    expect(phoneIds(tDesk)).toEqual([]);
    for (const [v, want] of expected) { if (v) chooseOpt(q<HTMLSelectElement>('#datasets-sort', tDesk)!, v); expect(cardIds(tDesk)).toEqual(want); }

    const layout = qa<HTMLButtonElement>('[aria-label="Dataset view"] button', tDesk);
    click(layout[1]!);
    expect(q('.cards', tDesk)).toBeNull();
    expect(qa('.dataset-list .m-row .split', tDesk)).toHaveLength(fixtures.length);
    expect(router.route.query.get('view')).toBe('list');
    click(layout[0]!);
    expect(cardIds(tDesk)).toEqual(expected.at(-1)![1]);
    expect(router.route.query.has('view')).toBe(false);

    const mm = stubMatchMedia(true);
    const { target: tPhone } = openDatasets('/datasets', sortApi);
    await until(() => q('.phone-list .m-row', tPhone), 'phone rows');
    expect(cardIds(tPhone)).toEqual([]);
    expect(q('[aria-label="Dataset view"]', tPhone)).toBeNull();
    for (const [v, want] of expected) { if (v) chooseOpt(q<HTMLSelectElement>('#datasets-sort', tPhone)!, v); expect(phoneIds(tPhone)).toEqual(want); }
    mm.setPhone(false);

    // Capability gating + disabled Sort on empty/error + ?add= dialogs.
    vi.spyOn(hub.api, 'datasets').mockResolvedValue([]);
    hub.features = ['cloud'];
    const { target: tEmp } = openDatasets();
    await until(() => q('.state', tEmp)?.textContent?.includes('No datasets yet'), 'empty state');
    expect([
      q('a[href="#/datasets/label"]', tEmp), q('button[aria-label="More dataset actions"]', tEmp),
      tEmp.textContent?.includes('Label images'), tEmp.textContent?.includes('have an agent label your images'),
      q<HTMLSelectElement>('#datasets-sort', tEmp)!.disabled, tEmp.textContent?.includes('Register a folder of images you have labeled (YOLO or COCO)'),
    ]).toEqual([null, null, false, false, true, true]);
    click(btn(tEmp, 'Register folder'));
    const folderDlg = await until(() => q<HTMLDialogElement>('dialog[open]'), 'folder dialog');
    expect(q('input[placeholder="e.g. D:/data/my-dataset"]', folderDlg)).not.toBeNull();
    folderDlg.close();

    hub.features = [LABEL_FEATURE]; flushSync();
    expect([qa('a[href="#/datasets/label"]', tEmp).length >= 2, Boolean(q('button[aria-label="More dataset actions"]', tEmp)), tEmp.textContent?.includes('have an agent label your images')]).toEqual([true, true, true]);

    vi.spyOn(hub.api, 'datasets').mockRejectedValue(new ApiError(500, 'err', 'boom'));
    const { target: tErr } = openDatasets();
    await until(() => q('.state', tErr)?.textContent?.includes('Could not load datasets'), 'error state');
    expect(q<HTMLSelectElement>('#datasets-sort', tErr)!.disabled).toBe(true);

    const normalApi = setupHub('normal');
    const go = vi.spyOn(router, 'go').mockImplementation((path: string) => { router.route = parse(`#${path}`); });
    const { target: tAdd } = openDatasets('/datasets', normalApi);
    await until(() => q('.card[data-name="fasteners"]', tAdd), 'rows');
    expect(q('dialog[open]')).toBeNull();
    router.route = parse('#/datasets?add=synthetic');
    const synDlg = await until(() => q<HTMLDialogElement>('dialog[open]'), 'synthetic dialog');
    expect(synDlg.textContent).toContain('Generate');
    click(btn(synDlg, 'Cancel'));
    await until(() => go.mock.calls.length > 0, 'URL change');
    expect(go).toHaveBeenLastCalledWith('/datasets', { replace: true });
    flushSync();
    expect(q('dialog[open]')).toBeNull();
  });

  it('polls pending generations/folder reads without aborting slow reads, pauses when hidden, and scopes markers per server', async () => {
    const FAKE = { toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] as ('setTimeout' | 'clearTimeout' | 'setInterval' | 'clearInterval')[] };
    const trackGen = (g: Parameters<typeof generationStarted>[0]) => (generationStarted(g), onTeardown(() => generationEnded(g)), g);
    const stepUntil = async (cond: () => boolean, stepMs = 250, max = 40) => { for (let i = 0; i < max && !cond(); i++) await tickFake(stepMs); };

    const before = await hub.api.datasets();
    trackGen({ server: hub.server, name: 'shapes-synth', since: Date.now(), ids: before.map((d) => d.id) });
    const list = vi.spyOn(hub.api, 'datasets');
    vi.useFakeTimers(FAKE);
    const { target } = openDatasets();
    await until(() => q('.card[data-name="fasteners"]', target), 'rows');
    const calls = list.mock.calls.length;
    await tickFake(3000);
    await until(() => list.mock.calls.length === calls + 1, 'first poll');
    await hub.api.createSyntheticDataset({ name: 'shapes-synth', images: 10, classes: ['circle'], imgsz: 64, seed: 0 });
    const shown = () => qa('.card[data-name]', target).some((r) => !before.some((d) => d.name === r.getAttribute('data-name')));
    await stepUntil(shown, 100);
    expect([shown(), pendingGeneration(hub.server)]).toEqual([true, null]);
    const after = list.mock.calls.length;
    await tickFake(9000);
    expect(list.mock.calls.length).toBe(after);

    // Slow read (>3s) is never aborted by next poll.
    const slowApi = setupHub('normal');
    trackGen({ server: hub.server, name: 'slow-synth', since: Date.now(), ids: (await slowApi.datasets()).map((d) => d.id) });
    let [slow, aborted] = [false, 0];
    const readSlow = slowApi.datasets.bind(slowApi);
    const list2 = vi.spyOn(slowApi, 'datasets').mockImplementation((s?: AbortSignal) =>
      !slow ? readSlow() : new Promise((ok, no) => {
        const t = setTimeout(() => void readSlow().then(ok, no), 4000);
        s?.addEventListener('abort', () => { aborted++; clearTimeout(t); no(new DOMException('aborted', 'AbortError')); });
      }),
    );
    const { target: t2 } = openDatasets('/datasets', slowApi);
    await until(() => q('.card[data-name="fasteners"]', t2), 'rows 2');
    slow = true;
    const calls2 = list2.mock.calls.length;
    await slowApi.createSyntheticDataset({ name: 'slow-synth', images: 10, classes: ['circle'], imgsz: 64, seed: 0 });
    await tickFake(6900);
    expect([list2.mock.calls.length - calls2, aborted]).toEqual([1, 0]);
    const shown2 = () => !!q('.card[data-name^="slow-synth"]', t2);
    await stepUntil(shown2);
    expect([shown2(), aborted, pendingGeneration(hub.server)]).toEqual([true, 0, null]);

    // Folder-read marker with normalized slashes.
    const fApi = setupHub('normal');
    trackGen({ server: hub.server, name: 'coco', since: Date.now(), ids: (await fApi.datasets()).map((d) => d.id), path: 'D:\\data\\coco\\', what: 'Reading coco' });
    let there = false;
    const readF = fApi.datasets.bind(fApi);
    vi.spyOn(fApi, 'datasets').mockImplementation(async () => {
      const l = await readF();
      return there ? [...l, { ...l[0]!, id: 'ds_c0c0', name: 'COCO 2017', path: 'D:/data/coco' }] : l;
    });
    const { target: tF } = openDatasets('/datasets', fApi);
    await until(() => q('.card[data-name="fasteners"]', tF), 'rows folder');
    expect((await until(() => q('.waiting', tF), 'note')).textContent).toBe('Reading coco, started just now: it shows up here when it is done');
    there = true;
    await stepUntil(() => !!q('.card[data-name="COCO 2017"]', tF));
    expect([Boolean(q('.card[data-name="COCO 2017"]', tF)), q('.waiting', tF), pendingGeneration(hub.server)]).toEqual([true, null, null]);

    // Hidden tab pauses polling until visible; foreign server marker stays untouched.
    const hApi = setupHub('normal');
    const hGen = trackGen({ server: hub.server, name: 'hidden-synth', since: Date.now(), ids: (await hApi.datasets()).map((d) => d.id) });
    const hList = vi.spyOn(hApi, 'datasets');
    const vis = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    const { target: tH } = openDatasets('/datasets', hApi);
    await until(() => q('.card[data-name="fasteners"]', tH), 'rows hidden');
    const hCalls = hList.mock.calls.length;
    await tickFake(9000);
    expect(hList.mock.calls.length).toBe(hCalls);
    vis.mockReturnValue('visible');
    await tickFake(3000);
    expect(hList.mock.calls.length).toBe(hCalls + 1);

    generationEnded(hGen);
    resetSubcase();
    stubDialogEnv();
    vi.useFakeTimers(FAKE);
    const oApi = setupHub('normal');
    const g = trackGen({ server: 'http://127.0.0.1:7915', name: 'shapes-synth', since: Date.now(), ids: (await oApi.datasets()).map((d) => d.id) });
    await oApi.createSyntheticDataset({ name: 'shapes-synth', images: 10, classes: ['circle'], imgsz: 64, seed: 0 });
    const oList = vi.spyOn(oApi, 'datasets');
    const { target: tO } = openDatasets('/datasets', oApi);
    await until(() => q('.card[data-name="fasteners"]', tO), 'rows other server');
    const oCalls = oList.mock.calls.length;
    await tickFake(9000);
    expect([oList.mock.calls.length, pendingGeneration(hub.server), pendingGeneration(g.server)]).toEqual([oCalls, null, g]);
    const newer = trackGen({ ...g, since: g.since + 1 });
    generationEnded(g);
    expect(pendingGeneration(g.server)).toEqual(newer);
    generationEnded(newer);
    expect(pendingGeneration(g.server)).toBeNull();
  });

  it('renders cards progressively without blocking on slow detail calls and retries transient failures on hub.back', async () => {
    const pApi = setupHub('normal');
    const realDs = pApi.dataset.bind(pApi);
    const slow = deferred<Awaited<ReturnType<typeof realDs>>>();
    vi.spyOn(pApi, 'dataset').mockImplementation((id: string) =>
      id === 'ds_fasteners' ? slow.promise : id === 'ds_shapes' ? Promise.reject(new ApiError(404, 'path_not_found', 'missing')) : realDs(id),
    );
    const { target } = openDatasets('/datasets', pApi);
    await until(() => q('.card[data-name="shapes"]', target)?.textContent?.includes('Folder missing'), 'fast datasets settled');
    const slowCard = q('.card[data-id="ds_fasteners"]', target)!;
    expect([slowCard.textContent?.includes('fasteners'), Boolean(q('.foot .sk, .foot [aria-hidden="true"]', slowCard)), q('.foot .strip', slowCard)]).toEqual([true, true, null]);
    slow.resolve(await realDs('ds_fasteners'));
    await until(() => q('.card[data-id="ds_fasteners"] .foot button, .card[data-id="ds_fasteners"] .foot .strip', target), 'slow strip');
    expect(q('.card[data-id="ds_fasteners"]', target)!.textContent).not.toContain('Folder missing');

    const rApi = setupHub('normal');
    const real2 = rApi.dataset.bind(rApi);
    let outage = true;
    vi.spyOn(rApi, 'dataset').mockImplementation((id: string) =>
      id === 'ds_fasteners' && outage ? Promise.reject(new ApiError(503, 'unavailable', 'temporary outage')) : real2(id),
    );
    const back = signal(0);
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
    const { target: t2 } = openDatasets('/datasets', rApi);
    await until(() => q('.card[data-id="ds_fasteners"] .foot .no-strip', t2), 'transient failure');
    outage = false; back.set(1); flushSync();
    await until(() => q('.card[data-id="ds_fasteners"] .foot button, .card[data-id="ds_fasteners"] .foot .strip', t2), 'recovered strip');
  });
});
