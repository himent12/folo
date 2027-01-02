// @vitest-environment happy-dom
// Consolidated Datasets list, AddDatasetDialog, and DatasetCard tests: missing folders, sorting, gating, ?add= dialogs, pending generation polling, progressive cards, and mosaic reload rules.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Dataset as DatasetT } from '$lib/api/types';
import { LABEL_FEATURE } from '$lib/label';
import { parse, router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import Dataset from '../Dataset';
import Datasets from '../Datasets';
import {
  button, clearToasts, click, deferred, makeStats, pressKey, q, qa, submitForm, typeInput, until, useDatasetDom,
} from '../dataset/testHelpers';
import { btn, chooseOpt, onTeardown, openRoute, resetSubcase, setupHub, stubDialogEnv, stubMatchMedia, teardownRoute, tickFake } from '../routeTestHarness.testing';
import AddDatasetDialog from './AddDatasetDialog';
import { datasetsChanged, generationEnded, generationStarted, pendingGeneration } from './changes';
import DatasetCard from './DatasetCard';
import type { ListedDataset } from './problem';

describe('Datasets list: missing folders, sort, gating, ?add= dialogs, polling, and progressive loading', () => {
  let api: MockApi;
  beforeEach(() => {
    stubDialogEnv();
    api = setupHub('normal');
    const read = api.dataset.bind(api);
    vi.spyOn(api, 'dataset').mockImplementation((id: string) =>
      id === 'ds_shapes' ? Promise.reject(new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone: 'D:/data/shapes' does not exist")) : read(id));
  });
  afterEach(teardownRoute);

  const openDatasets = (path = '/datasets', customApi?: MockApi) => openRoute(path, () => <Datasets />, { api: customApi });
  const openDataset = (path: string, customApi?: MockApi) => openRoute(path, () => <Dataset />, { api: customApi });
  const openReady = async (customApi?: MockApi, sel = '.card[data-name="fasteners"]') => { const res = openDatasets('/datasets', customApi); await until(() => q(sel, res.target), sel); return res; };
  const synth = (targetApi: MockApi, name: string) => targetApi.createSyntheticDataset({ name, images: 10, classes: ['circle'], imgsz: 64, seed: 0 });

  it('marks missing folders, excludes stale images from header total, caches checks, and removes from detail page', async () => {
    const all = await hub.api.datasets(), images = (d: (typeof all)[number]) => d.splits.train + d.splits.val + d.splits.test;
    const want = all.filter((d) => d.id !== 'ds_shapes').reduce((a, d) => a + images(d), 0).toLocaleString('en-US');
    expect(want).not.toBe(all.reduce((a, d) => a + images(d), 0).toLocaleString('en-US'));
    const read = vi.mocked(hub.api.dataset), issues = vi.spyOn(hub.api, 'datasetIssues'), asked = () => read.mock.calls.filter(([id]) => id === 'ds_shapes').length;

    const { target } = openDatasets(); await until(() => q('.card[data-name="shapes"]', target)?.textContent?.includes('Folder missing'), 'shapes row');
    const shapes = all.find((d) => d.id === 'ds_shapes')!;
    expect([
      q('.card[data-name="shapes"]', target)!.textContent?.includes('Folder missing'), q('.card[data-name="fasteners"]', target)!.textContent?.includes('Folder missing'),
      target.textContent?.includes(`${all.length} datasets · ${want} images`), q('.card[data-name="shapes"] .facts', target)!.textContent?.includes(`${images(shapes).toLocaleString('en-US')} images (last known) ·`),
      q('.card[data-name="fasteners"] .facts', target)!.textContent?.includes('last known'), asked(),
    ]).toEqual([true, false, true, true, false, 1]);

    const { target: tPage } = openDataset('/datasets/ds_shapes');
    await until(() => q('h1', tPage)?.textContent === 'shapes' && tPage.textContent?.includes('Put it back and press Retry'), 'detail page');
    expect(tPage.textContent).toContain('Folder missing');
    const { target: t2 } = openDatasets(); await until(() => q('.card[data-name="shapes"]', t2)?.textContent?.includes('Folder missing'), 'mark again');
    expect([asked(), issues.mock.calls.filter(([id]) => id === 'ds_shapes').length]).toEqual([1, 0]);
    document.dispatchEvent(new Event('visibilitychange')); await until(() => asked() === 2, 'rechecked on visibilitychange');

    const { target: tRetry } = openDataset('/datasets/ds_shapes'), retry = await until(() => qa<HTMLButtonElement>('button', tRetry).find((b) => b.textContent?.trim() === 'Retry'), 'Retry');
    expect(asked()).toBe(2); retry.click(); await until(() => asked() === 3, 'rechecked on Retry'); await until(() => tRetry.textContent?.includes('Folder missing'), 'error back');
    const go = vi.spyOn(router, 'go').mockImplementation(() => {}), del = vi.spyOn(hub.api, 'deleteDataset');
    click(btn(tRetry, 'Remove from FOLO')); click(await until(() => qa<HTMLButtonElement>('dialog[open] button').find((b) => b.textContent?.trim() === 'Remove from FOLO'), 'confirmation'));
    await until(() => go.mock.calls.length > 0, 'redirect');
    expect([go.mock.calls.at(-1), del.mock.calls.at(-1)]).toEqual([['/datasets', { replace: true }], ['ds_shapes', { files: false }]]);
  });

  it('refreshes, sorts on desktop & phone, gates labeling, handles ?add= dialogs, polls pending generations, and loads cards progressively', async () => {
    const list = vi.spyOn(hub.api, 'datasets'); await openReady(); const calls = list.mock.calls.length;
    datasetsChanged(); await until(() => list.mock.calls.length === calls + 1, 'datasetsChanged');
    document.dispatchEvent(new Event('visibilitychange')); await until(() => list.mock.calls.length === calls + 2, 'visibilitychange');

    const sortApi = new MockApi('normal', 0), base = await sortApi.dataset((await sortApi.datasets())[0]!.id);
    const mk = (id: string, name: string, train: number, classes: string[], boxes?: number) => ({ ...base, id, name, splits: { train, val: 0, test: 0 }, classes, stats: boxes === undefined ? undefined : { ...base.stats!, boxes } });
    const fixtures = [mk('ds_b', 'beta', 100, ['a', 'b'], 100), mk('ds_a2', 'Alpha', 50, ['a', 'b', 'c', 'd'], 500), mk('ds_a1', 'alpha', 50, ['a', 'b'], 500), mk('ds_miss', 'missing', 999, ['a', 'b', 'c'])];
    vi.spyOn(sortApi, 'datasets').mockResolvedValue(fixtures);
    vi.spyOn(sortApi, 'dataset').mockImplementation((id) => (id === 'ds_miss' ? Promise.reject(new ApiError(404, 'path_not_found', 'missing')) : Promise.resolve(fixtures.find((d) => d.id === id)!)));
    const expected: [string | null, string[]][] = [[null, ['ds_a1', 'ds_a2', 'ds_b', 'ds_miss']], ['images', ['ds_b', 'ds_a1', 'ds_a2', 'ds_miss']], ['boxes', ['ds_a1', 'ds_a2', 'ds_b', 'ds_miss']], ['classes', ['ds_a2', 'ds_miss', 'ds_a1', 'ds_b']]];
    const cardIds = (t: HTMLElement) => qa<HTMLElement>('.cards .card', t).map((el) => el.dataset.id), phoneIds = (t: HTMLElement) => qa<HTMLAnchorElement>('.phone-list .m-row > a', t).map((el) => el.getAttribute('href')?.replace('#/datasets/', ''));
    const { target: tDesk } = openDatasets('/datasets', sortApi); await until(() => q('.card[data-name="missing"]', tDesk)?.textContent?.includes('Folder missing'), 'cards');
    expect(phoneIds(tDesk)).toEqual([]);
    for (const [v, want] of expected) { if (v) chooseOpt(q<HTMLSelectElement>('#datasets-sort', tDesk)!, v); expect(cardIds(tDesk)).toEqual(want); }
    const layout = qa<HTMLButtonElement>('[aria-label="Dataset view"] button', tDesk); click(layout[1]!);
    expect([q('.cards', tDesk), qa('.dataset-list .m-row .split', tDesk).length, router.route.query.get('view')]).toEqual([null, fixtures.length, 'list']);
    click(layout[0]!); expect([cardIds(tDesk), router.route.query.has('view')]).toEqual([expected.at(-1)![1], false]);

    const mm = stubMatchMedia(true), { target: tPhone } = await openReady(sortApi, '.phone-list .m-row');
    expect([cardIds(tPhone), q('[aria-label="Dataset view"]', tPhone)]).toEqual([[], null]);
    for (const [v, want] of expected) { if (v) chooseOpt(q<HTMLSelectElement>('#datasets-sort', tPhone)!, v); expect(phoneIds(tPhone)).toEqual(want); }
    mm.setPhone(false);

    vi.spyOn(hub.api, 'datasets').mockResolvedValue([]); hub.features = ['cloud'];
    const { target: tEmp } = openDatasets(); await until(() => q('.state', tEmp)?.textContent?.includes('No datasets yet'), 'empty state');
    expect([q('a[href="#/datasets/label"]', tEmp), q('button[aria-label="More dataset actions"]', tEmp), tEmp.textContent?.includes('Label images'), tEmp.textContent?.includes('have an agent label your images'), q<HTMLSelectElement>('#datasets-sort', tEmp)!.disabled, tEmp.textContent?.includes('Register a folder of images you have labeled (YOLO or COCO)')]).toEqual([null, null, false, false, true, true]);
    click(btn(tEmp, 'Register folder')); const folderDlg = await until(() => q<HTMLDialogElement>('dialog[open]'), 'folder dialog');
    expect(q('input[placeholder="e.g. /data/my-dataset or C:/data/my-dataset"]', folderDlg)).not.toBeNull(); folderDlg.close();
    hub.features = [LABEL_FEATURE]; flushSync();
    expect([qa('a[href="#/datasets/label"]', tEmp).length >= 2, Boolean(q('button[aria-label="More dataset actions"]', tEmp)), tEmp.textContent?.includes('have an agent label your images')]).toEqual([true, true, true]);

    vi.spyOn(hub.api, 'datasets').mockRejectedValue(new ApiError(500, 'err', 'boom'));
    const { target: tErr } = openDatasets(); await until(() => q('.state', tErr)?.textContent?.includes('Could not load datasets'), 'error state');
    expect(q<HTMLSelectElement>('#datasets-sort', tErr)!.disabled).toBe(true);

    const normalApi = setupHub('normal'), go = vi.spyOn(router, 'go').mockImplementation((path) => { router.route = parse(`#${path}`); });
    await openReady(normalApi); expect(q('dialog[open]')).toBeNull(); router.route = parse('#/datasets?add=synthetic');
    const synDlg = await until(() => q<HTMLDialogElement>('dialog[open]'), 'synthetic dialog'); expect(synDlg.textContent).toContain('Generate');
    click(btn(synDlg, 'Cancel')); await until(() => go.mock.calls.length > 0, 'URL change');
    expect(go).toHaveBeenLastCalledWith('/datasets', { replace: true }); flushSync(); expect(q('dialog[open]')).toBeNull();

    const pApi = setupHub('normal'), realDs = pApi.dataset.bind(pApi), slow = deferred<Awaited<ReturnType<typeof realDs>>>();
    vi.spyOn(pApi, 'dataset').mockImplementation((id) => id === 'ds_fasteners' ? slow.promise : id === 'ds_shapes' ? Promise.reject(new ApiError(404, 'path_not_found', 'missing')) : realDs(id));
    const { target: tProg } = openDatasets('/datasets', pApi); await until(() => q('.card[data-name="shapes"]', tProg)?.textContent?.includes('Folder missing'), 'fast datasets settled');
    const slowCard = q('.card[data-id="ds_fasteners"]', tProg)!;
    expect([slowCard.textContent?.includes('fasteners'), Boolean(q('.foot .sk, .foot [aria-hidden="true"]', slowCard)), q('.foot .strip', slowCard)]).toEqual([true, true, null]);
    slow.resolve(await realDs('ds_fasteners')); await until(() => q('.card[data-id="ds_fasteners"] .foot button, .card[data-id="ds_fasteners"] .foot .strip', tProg), 'slow strip');
    expect(q('.card[data-id="ds_fasteners"]', tProg)!.textContent).not.toContain('Folder missing');

    const rApi = setupHub('normal'), real2 = rApi.dataset.bind(rApi), back = signal(0); let outage = true;
    vi.spyOn(rApi, 'dataset').mockImplementation((id) => (id === 'ds_fasteners' && outage ? Promise.reject(new ApiError(503, 'unavailable', 'temporary outage')) : real2(id)));
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
    const { target: tRec } = openDatasets('/datasets', rApi); await until(() => q('.card[data-id="ds_fasteners"] .foot .no-strip', tRec), 'transient failure');
    outage = false; back.set(1); flushSync(); await until(() => q('.card[data-id="ds_fasteners"] .foot button, .card[data-id="ds_fasteners"] .foot .strip', tRec), 'recovered strip');
  });

  it('polls pending generations/folder reads without aborting slow reads, pauses when hidden, and scopes markers per server', async () => {
    const FAKE = { toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] as ('setTimeout' | 'clearTimeout' | 'setInterval' | 'clearInterval')[] };
    const trackGen = (g: Parameters<typeof generationStarted>[0]) => (generationStarted(g), onTeardown(() => generationEnded(g)), g);
    const stepUntil = async (cond: () => boolean, stepMs = 250, max = 40) => { for (let i = 0; i < max && !cond(); i++) await tickFake(stepMs); };

    const before = await hub.api.datasets(); trackGen({ server: hub.server, name: 'shapes-synth', since: Date.now(), ids: before.map((d) => d.id) });
    const list = vi.spyOn(hub.api, 'datasets'); vi.useFakeTimers(FAKE);
    const { target } = await openReady(), calls = list.mock.calls.length;
    await tickFake(3000); await until(() => list.mock.calls.length === calls + 1, 'first poll'); await synth(hub.api as MockApi, 'shapes-synth');
    const shown = () => qa('.card[data-name]', target).some((r) => !before.some((d) => d.name === r.getAttribute('data-name')));
    await stepUntil(shown, 100); expect([shown(), pendingGeneration(hub.server)]).toEqual([true, null]);
    const after = list.mock.calls.length; await tickFake(9000); expect(list.mock.calls.length).toBe(after);

    const slowApi = setupHub('normal'); trackGen({ server: hub.server, name: 'slow-synth', since: Date.now(), ids: (await slowApi.datasets()).map((d) => d.id) });
    let slow = false, aborted = 0; const readSlow = slowApi.datasets.bind(slowApi);
    const list2 = vi.spyOn(slowApi, 'datasets').mockImplementation((s?: AbortSignal) => !slow ? readSlow() : new Promise((ok, no) => { const t = setTimeout(() => void readSlow().then(ok, no), 4000); s?.addEventListener('abort', () => { aborted++; clearTimeout(t); no(new DOMException('aborted', 'AbortError')); }); }));
    const { target: t2 } = await openReady(slowApi); slow = true; const calls2 = list2.mock.calls.length; await synth(slowApi, 'slow-synth');
    await tickFake(6900); expect([list2.mock.calls.length - calls2, aborted]).toEqual([1, 0]);
    const shown2 = () => !!q('.card[data-name^="slow-synth"]', t2); await stepUntil(shown2); expect([shown2(), aborted, pendingGeneration(hub.server)]).toEqual([true, 0, null]);

    const fApi = setupHub('normal'), readF = fApi.datasets.bind(fApi);
    trackGen({ server: hub.server, name: 'coco', since: Date.now(), ids: (await fApi.datasets()).map((d) => d.id), path: 'D:\\data\\coco\\', what: 'Reading coco' });
    let there = false; vi.spyOn(fApi, 'datasets').mockImplementation(async () => { const l = await readF(); return there ? [...l, { ...l[0]!, id: 'ds_c0c0', name: 'COCO 2017', path: 'D:/data/coco' }] : l; });
    const { target: tF } = await openReady(fApi); expect((await until(() => q('.waiting', tF), 'note')).textContent).toBe('Reading coco, started just now: it shows up here when it is done');
    there = true; await stepUntil(() => !!q('.card[data-name="COCO 2017"]', tF)); expect([Boolean(q('.card[data-name="COCO 2017"]', tF)), q('.waiting', tF), pendingGeneration(hub.server)]).toEqual([true, null, null]);

    const hApi = setupHub('normal'), hGen = trackGen({ server: hub.server, name: 'hidden-synth', since: Date.now(), ids: (await hApi.datasets()).map((d) => d.id) });
    const hList = vi.spyOn(hApi, 'datasets'), vis = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    await openReady(hApi); const hCalls = hList.mock.calls.length; await tickFake(9000); expect(hList.mock.calls.length).toBe(hCalls);
    vis.mockReturnValue('visible'); await tickFake(3000); expect(hList.mock.calls.length).toBe(hCalls + 1);

    generationEnded(hGen); resetSubcase(); stubDialogEnv(); vi.useFakeTimers(FAKE);
    const oApi = setupHub('normal'), g = trackGen({ server: 'http://127.0.0.1:7915', name: 'shapes-synth', since: Date.now(), ids: (await oApi.datasets()).map((d) => d.id) });
    await synth(oApi, 'shapes-synth'); const oList = vi.spyOn(oApi, 'datasets'); await openReady(oApi); const oCalls = oList.mock.calls.length;
    await tickFake(9000); expect([oList.mock.calls.length, pendingGeneration(hub.server), pendingGeneration(g.server)]).toEqual([oCalls, null, g]);
    const newer = trackGen({ ...g, since: g.since + 1 }); generationEnded(g); expect(pendingGeneration(g.server)).toEqual(newer);
    generationEnded(newer); expect(pendingGeneration(g.server)).toBeNull();
  });

  it('formats four-digit dataset totals with thousands grouping in the filter live region', async () => {
    const sample = (await api.datasets())[0]!;
    const many = Array.from({ length: 1000 }, (_, i) => ({ ...sample, id: `ds_${i}`, name: `ds-${i}` }));
    const bigApi = new MockApi('normal', 0);
    vi.spyOn(bigApi, 'datasets').mockResolvedValue(many);
    vi.spyOn(bigApi, 'dataset').mockImplementation(async (id) => many.find((d) => d.id === id) ?? sample);
    vi.spyOn(bigApi, 'datasetImages').mockResolvedValue({ total: 0, images: [] });
    const { target } = openDatasets('/datasets?view=list&q=ds-0', bigApi);
    const status = () => q('[data-filter-status]', target)?.textContent ?? '';
    await until(() => status().includes('1,000 datasets'), 'grouped filtered status');
    expect(status()).toBe('Showing 1 of 1,000 datasets.');
    const search = q<HTMLInputElement>('input[type="search"]', target)!;
    typeInput(search, '');
    await until(() => status() === 'Showing all 1,000 datasets.', 'grouped cleared status');
  });
});

describe('AddDatasetDialog & DatasetCard', () => {
  const env = useDatasetDom();
  const pathInput = () => q<HTMLInputElement>('input[id$="-path"]'), submitBtn = () => q<HTMLButtonElement>('button[type="submit"]');
  const describedText = (el: HTMLElement) => document.getElementById(el.getAttribute('aria-describedby')?.split(' ')[0] ?? '')?.textContent;
  async function register(path: string, known?: { id: string; name: string }[]) {
    clearToasts(); const go = vi.spyOn(router, 'go').mockImplementation(() => {}); go.mockClear();
    env.open(AddDatasetDialog, { open: true, known }); typeInput(pathInput(), path); submitForm(pathInput().form!);
    await until(() => toast.items.length > 0 || q('.err'), 'registration response');
    return go;
  }

  it('validates AddDatasetDialog folder/synthetic inputs, pending reads, background completions, and epoch/connecting guards', async () => {
    env.open(AddDatasetDialog, { open: true }); expect([qa('.field').length > 2, undescribedFields(document)]).toEqual([true, []]);
    click(qa<HTMLButtonElement>('[role="tab"]').at(-1)!); expect(undescribedFields(document)).toEqual([]);

    env.open(AddDatasetDialog, { open: true, mode: 'folder' }); expect([submitBtn().disabled, !!describedText(submitBtn())]).toEqual([true, true]);
    const p = typeInput(pathInput(), 'D:/data/my dataset'); expect([submitBtn().disabled, submitBtn().hasAttribute('aria-describedby')]).toEqual([false, false]);
    const nameEl = q<HTMLInputElement>('input[id$="-name"]'); typeInput(nameEl, 'my dataset!'); submitBtn().focus(); submitForm(p.form!);
    expect([submitBtn().disabled, !!describedText(submitBtn()), document.activeElement === nameEl]).toEqual([true, true, true]);
    typeInput(pathInput(), 'relative/folder'); submitBtn().focus(); submitForm(); expect([pathInput().getAttribute('aria-invalid'), document.activeElement === pathInput()]).toEqual(['true', true]);

    env.open(AddDatasetDialog, { open: true }); typeInput(pathInput(), '"D:\\data\\shapes"'); expect(q<HTMLInputElement>('input[id$="-name"]').placeholder).toBe('shapes');
    for (const [path, known, expectedGo, expectedToast] of [
      ['D:\\data\\shapes\\', [{ id: 'ds_fasteners', name: 'fasteners' }, { id: 'ds_shapes', name: 'shapes' }], '/datasets/ds_shapes', { tone: 'info', title: 'Already registered as shapes' }],
      ['D:/data/shapes-hard', undefined, '/datasets/ds_shapes_hard', { title: 'Already registered as shapes-hard' }],
      [' "D:\\data\\shapes" ', [{ id: 'ds_fasteners', name: 'fasteners' }], '/datasets/ds_shapes', { tone: 'success', title: 'Dataset registered' }],
    ] as const) { const go = await register(path, known ? [...known] : undefined); expect(toast.items[0]).toMatchObject(expectedToast); expect(go).toHaveBeenCalledWith(expectedGo); }

    env.resetSubcase();
    const create = vi.spyOn(env.api, 'createDataset'); create.mockRejectedValueOnce(new ApiError(400, 'unknown_format', "'D:/data/images-only' has 2 images but no labels", 'label them first'));
    await register('D:/data/images-only', []); expect([q('.err').textContent?.includes('Label them first: an agent can draw the boxes in Label images.'), q('.err a')?.getAttribute('href')]).toEqual([true, '#/datasets/label']);
    const ds = await env.api.dataset('ds_shapes'); create.mockResolvedValueOnce({ ...ds, id: 'ds_new', name: 'bccd', splits: { train: 0, val: 0, test: 72 } });
    await register('D:/data/bccd/annotations/instances_test.json', [{ id: 'ds_shapes', name: 'shapes' }]);
    expect(create.mock.lastCall![0]).not.toHaveProperty('name');
    expect(toast.items[0]).toMatchObject({ title: 'Dataset registered', detail: 'bccd · all 72 images are in the test split, none to train on' });

    create.mockRestore();
    const read = env.api.createDataset.bind(env.api), gate = deferred<DatasetT>();
    vi.spyOn(env.api, 'createDataset').mockImplementation((b) => gate.promise.then(() => read(b))); vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(AddDatasetDialog, { open: true, known: [] }); typeInput(pathInput(), 'D:\\data\\shapes'); submitForm();
    await until(() => pendingGeneration(hub.server), 'pending generation'); expect(pendingGeneration(hub.server)).toMatchObject({ name: 'shapes', path: 'D:\\data\\shapes', what: 'Reading shapes' });
    gate.resolve({} as DatasetT); await vi.waitFor(() => expect(pendingGeneration(hub.server)).toBeNull());

    const failGate = deferred<DatasetT>(); vi.spyOn(env.api, 'createDataset').mockImplementation(() => failGate.promise);
    env.open(AddDatasetDialog, { open: true, known: [] }); typeInput(pathInput(), 'D:/data/coco'); submitForm(); await until(() => pendingGeneration(hub.server), 'pending coco');
    try { window.dispatchEvent(new Event('beforeunload')); failGate.reject(new ApiError(0, 'network', 'Cannot reach the FOLO server.')); await new Promise((r) => setTimeout(r)); expect([pendingGeneration(hub.server), q('.err')]).toEqual([expect.objectContaining({ path: 'D:/data/coco', what: 'Reading coco' }), null]); } finally { window.dispatchEvent(new Event('pageshow')); }
    flushSync(); expect([q('.err')?.textContent?.includes("Can't reach the FOLO server"), pendingGeneration(hub.server)]).toEqual([true, null]);

    env.resetSubcase();
    const ds2 = await env.api.dataset('ds_shapes'), go2 = vi.spyOn(router, 'go').mockImplementation(() => {}), g1 = deferred<DatasetT>();
    vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g1.promise);
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' }); submitForm();
    expect([q<HTMLFieldSetElement>('fieldset').disabled, q('p[role="status"]')?.textContent?.includes('Generating 1,000 images…')]).toEqual([true, true]);
    click(button('Close')!); expect(toast.items.at(-1)).toMatchObject({ tone: 'info', title: 'Still generating 1,000 images' });
    g1.resolve(ds2); await vi.waitFor(() => expect(toast.items.at(-1)?.title).toBe('Synthetic dataset ready')); expect(go2).not.toHaveBeenCalled();
    toast.items.at(-1)!.action!.run(); expect(go2).toHaveBeenCalledWith('/datasets/ds_shapes');

    go2.mockClear(); const g2 = deferred<DatasetT>(), open = signal(true); vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g2.promise);
    env.mount(() => <AddDatasetDialog bind:open={open} mode="synthetic" />); submitForm(); open.set(false); flushSync(); open.set(true); flushSync(); const before = toast.items.length;
    g2.resolve(ds2); await until(() => q('dialog')?.textContent?.includes('Synthetic dataset ready'), 'dialog status'); expect([open.peek(), go2.mock.calls.length, toast.items.length]).toEqual([true, 0, before]);
    for (const ok of [true, false]) {
      const g = deferred<DatasetT>(); vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'synthetic' }); submitForm(); env.unmount(); if (ok) g.resolve(ds2); else g.reject(new ApiError(500, 'internal', 'disk full'));
      await vi.waitFor(() => expect(toast.items.at(-1)).toMatchObject(ok ? { title: 'Synthetic dataset ready' } : { tone: 'error' })); expect(go2).not.toHaveBeenCalled();
    }

    const createSyn = vi.spyOn(env.api, 'createSyntheticDataset');
    for (const { label, bad, msg, good, key, want, attrs } of [
      { label: 'Seed', bad: ['9007199254740993', '9007199254740990.5', '1e3'], msg: 'A whole number from 0 to 9,007,199,254,740,991.', good: '4294967296', key: 'seed' as const, want: 4294967296 },
      { label: 'Images', bad: ['10.5', '0', '100001'], msg: 'A whole number from 1 to 100,000.', good: '1', key: 'images' as const, want: 1, attrs: ['1', '100000', '1'] },
    ]) {
      createSyn.mockClear(); env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
      const field = qa('.field').find((f) => f.querySelector('label')?.textContent === label)!, input = q<HTMLInputElement>('input', field);
      if (attrs) expect([input.min, input.max, input.step]).toEqual(attrs);
      for (const v of bad) { typeInput(input, v); submitForm(); expect(q('.msg.error', field)?.textContent).toBe(msg); }
      expect(createSyn).not.toHaveBeenCalled(); typeInput(input, good); submitForm(); await vi.waitFor(() => expect(createSyn).toHaveBeenCalledOnce()); expect(createSyn.mock.calls[0]![0][key]).toBe(want);
    }
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    const imagesEl = q<HTMLInputElement>('input[id$="-images"]'), seedEl = q<HTMLInputElement>('input[id$="-seed"]'), clsInput = q<HTMLInputElement>('input[id$="-classes"]');
    typeInput(imagesEl, '10.5'); typeInput(seedEl, 'abc'); submitBtn().focus(); submitForm(); expect(document.activeElement).toBe(imagesEl);
    typeInput(imagesEl, '10'); submitBtn().focus(); submitForm(); expect(document.activeElement).toBe(seedEl);
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, car, dog'); pressKey(clsInput, 'Enter'); expect([qa('.chip').length, describedText(clsInput)?.includes('8 of 8')]).toEqual([8, true]);

    createSyn.mockClear(); env.open(AddDatasetDialog, { open: true, mode: 'synthetic', known: [{ id: 'ds_a', name: 'shapes-synth' }, { id: 'ds_b', name: 'bccd' }] });
    const sname = q<HTMLInputElement>('input[id$="-sname"]'); expect(sname.placeholder).toBe('shapes-synth-2');
    typeInput(sname, 'BCCD'); expect(describedText(sname)).toBe('A dataset is already called BCCD. Another name tells them apart.');
    typeInput(sname, ''); submitForm(); await vi.waitFor(() => expect(createSyn).toHaveBeenCalled()); expect(createSyn.mock.calls[0]![0].name).toBe('shapes-synth-2');

    env.resetSubcase();
    const sample = (await env.api.datasets())[0]!, go3 = vi.spyOn(router, 'go').mockImplementation(() => {});
    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock'; const g = deferred<DatasetT>(); vi.spyOn(env.api, 'createDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] }); typeInput(pathInput(), 'D:/data/shapes'); submitForm();
      interrupt(); g.resolve({ ...sample, id: 'ds_stale' }); await Promise.resolve(); await Promise.resolve(); flushSync(); expect([go3.mock.calls.length, toast.items.length]).toEqual([0, 0]);
    }
    const createReg = vi.spyOn(env.api, 'createDataset'); createReg.mockClear(); hub.mode = 'connecting';
    env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] }); typeInput(pathInput(), 'D:/data/shapes');
    expect(submitBtn().disabled).toBe(true); submitForm(); await Promise.resolve(); expect(createReg).not.toHaveBeenCalled();
    const preflight = deferred<DatasetT[]>(); vi.spyOn(env.api, 'datasets').mockImplementationOnce(() => preflight.promise);
    hub.mode = 'mock'; env.open(AddDatasetDialog, { open: true, mode: 'folder' }); typeInput(pathInput(), 'D:/data/shapes'); submitForm();
    hub.mode = 'connecting'; preflight.resolve([]); await Promise.resolve(); await Promise.resolve(); expect(createReg).not.toHaveBeenCalled();
  });

  it('reloads DatasetCard mosaics on recovery/changes/retry/revision/stats and skips redundant progressive stats fetches', async () => {
    async function mountCard(initial: (first: ListedDataset) => ListedDataset) {
      vi.stubGlobal('IntersectionObserver', undefined);
      const [first] = await env.api.datasets(), asked = vi.spyOn(env.api, 'datasetImages'), ds = signal<ListedDataset>(initial(first!));
      env.mount(() => <DatasetCard dataset={ds.get()} />);
      return { first: first!, ds, asked };
    }
    const { first, ds, asked } = await mountCard((f) => ({ ...f, problem: 'missing' }));
    expect([asked.mock.calls.length, !!q('.mosaic .none', env.target)]).toEqual([0, true]);
    ds.set({ ...first }); flushSync(); expect(asked).toHaveBeenCalledTimes(1);
    await until(() => q('.mosaic .dsimg', env.target), 'mosaic'); expect(q('.mosaic .none', env.target)).toBeNull();
    ds.set({ ...first }); flushSync(); expect(asked).toHaveBeenCalledTimes(1);
    ds.set({ ...first, splits: { ...first.splits, train: first.splits.train + 8 } }); flushSync(); expect(asked).toHaveBeenCalledTimes(2);

    env.resetSubcase();
    const real = env.api.datasetImages.bind(env.api); let down = true;
    vi.spyOn(env.api, 'datasetImages').mockImplementation((...a) => (down ? Promise.reject(new Error('offline')) : real(...a)));
    const r = await mountCard((f) => ({ ...f })), retry = await until(() => q<HTMLButtonElement>('.mosaic .none button', env.target), 'Retry button');
    expect(retry.getAttribute('aria-label')).toBe(`Retry the images of ${r.first.name}`);
    click(retry); expect(r.asked).toHaveBeenCalledTimes(2); await until(() => q('.mosaic .none button', env.target), 'still failed');
    down = false; r.ds.set({ ...r.first }); flushSync(); expect(r.asked).toHaveBeenCalledTimes(3); await until(() => q('.mosaic .dsimg', env.target), 'recovered mosaic');

    env.resetSubcase();
    const detail = await env.api.dataset((await env.api.datasets())[0]!.id), p = await mountCard((f) => ({ ...f, stats: undefined, pending: true }));
    expect(p.asked).toHaveBeenCalledTimes(1); p.ds.set({ ...detail }); flushSync(); expect(p.asked).toHaveBeenCalledTimes(1);
    p.ds.set({ ...detail, stats: { ...detail.stats!, boxes: detail.stats!.boxes + 3 } }); flushSync(); expect(p.asked).toHaveBeenCalledTimes(2);

    env.resetSubcase();
    vi.spyOn(env.api, 'imageUrl').mockImplementation(async (dsId, imgId, thumb) => `/api/datasets/${dsId}/images/${imgId}${thumb ? `?thumb=${thumb}` : ''}`);
    const rev = await mountCard((f) => ({ ...f, revision: 'rev-a' })), imgSrc = () => q<HTMLImageElement>('.mosaic .dsimg img', env.target)?.getAttribute('src');
    await until(imgSrc, 'initial mosaic'); expect(imgSrc()).not.toContain('rev=');
    rev.ds.set({ ...rev.first, revision: 'rev-b' }); flushSync(); await until(() => imgSrc()?.includes('rev=1'), 'rev=1');
    const withStats: ListedDataset = { ...rev.first, revision: undefined, stats: makeStats({ boxes: 10, class_counts: [5, 5], box_size_hist: { edges: [0, 1], counts: [10] }, boxes_per_image_hist: { edges: [0, 5], counts: [4] } }) };
    rev.ds.set(withStats); flushSync(); const beforeSwap = rev.asked.mock.calls.length;
    rev.ds.set({ ...withStats, stats: { ...withStats.stats!, class_counts: [4, 6] } }); flushSync(); expect(rev.asked).toHaveBeenCalledTimes(beforeSwap + 1);
  });
});
