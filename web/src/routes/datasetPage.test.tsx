// @vitest-environment happy-dom
// The dataset page: trainability gating, focus/visibility refresh, inspector history, class chips, and Stats shortcut.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Dataset from './Dataset';
import { btn, deferred, onTeardown, openRoute, q, qa, resetSubcase, settle, setupHub, stubDialogEnv, teardownRoute, textOf, until } from './routeTestHarness.testing';

let api: MockApi;
beforeEach(() => { stubDialogEnv(); api = setupHub('normal'); });
afterEach(teardownRoute);

const open = (path: string) => openRoute(path, () => <Dataset />);
const hash = () => decodeURIComponent(location.hash);

describe('Dataset page', () => {
  it('gates Train on train split, shows format tag & tab counts, and refreshes on focus/visibilitychange', async () => {
    const read = api.dataset.bind(api);
    const spy = vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => ({ ...(await read(id)), splits: { train: 0, val: 0, test: 72 } }));
    const { target } = open('/datasets/ds_shapes');
    expect((await until(() => q('.no-train', target), 'notice')).textContent).toContain('No training images: all 72 images are in the test split.');
    const train = btn(target, /Train on this dataset/);
    expect([train.disabled, document.getElementById(train.getAttribute('aria-describedby')!)?.textContent]).toEqual([true, 'No training images in this dataset']);
    spy.mockRestore();

    const { target: tOk } = open('/datasets/ds_shapes');
    const link = await until(() => qa<HTMLAnchorElement>('a', tOk).find((a) => a.textContent?.includes('Train on this dataset')), 'Train link');
    expect([link.getAttribute('href'), q('.no-train', tOk)]).toEqual(['#/runs/new?dataset=ds_shapes', null]);

    const ds = await api.dataset('ds_shapes_hard');
    const { target: tHard } = open('/datasets/ds_shapes_hard');
    expect((await until(() => q('.page header .title-line .badge-slot', tHard), 'format tag')).textContent).toBe(ds.format);
    expect(q('.page header .sub', tHard)?.textContent).not.toContain(ds.format);
    const tabs = await until(() => {
      const t = qa('[role="tab"]', tHard).map(textOf);
      return t.length === 2 && /findings?$/.test(t[1] ?? '') ? t : null;
    }, 'tabs with findings');
    expect([tabs[0]!.includes('5,000'), /^Images ?[\d,]+$/.test(tabs[0]!), /^Statistics ?· \d+ findings?$/.test(tabs[1]!)]).toEqual([true, true, true]);

    // Focus/visibilitychange refresh: skips images when unchanged, reloads on count/issue changes, checks after dataset.
    let [trainCount, answered]: [number | null, number] = [null, 0];
    const one = vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => {
      const d = await read(id);
      answered++;
      return trainCount === null ? d : { ...d, splits: { ...d.splits, train: trainCount } };
    });
    const list = vi.spyOn(api, 'datasetImages');
    const { target: tRef } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', tRef), 'grid');
    expect(q('header', tRef)?.textContent).not.toContain('7 train');
    const reads = list.mock.calls.length;
    window.dispatchEvent(new Event('focus'));
    expect(one).toHaveBeenCalledTimes(2);
    await until(() => answered === 2, 'second answer');
    await settle();
    expect(list.mock.calls.length).toBe(reads);

    trainCount = 7;
    document.dispatchEvent(new Event('visibilitychange'));
    expect(one).toHaveBeenCalledTimes(3);
    await until(() => q('header', tRef)?.textContent?.includes('7 train') && list.mock.calls.length > reads, 'reloaded');

    const readIssues = api.datasetIssues.bind(api);
    let extraErr = 0;
    vi.spyOn(api, 'datasetIssues').mockImplementation(async (id, qOpts) => {
      const res = await readIssues(id, qOpts);
      return extraErr && res.counts ? { ...res, counts: { ...res.counts, error: res.counts.error + extraErr } } : res;
    });
    const beforeIssues = list.mock.calls.length;
    extraErr = 1;
    window.dispatchEvent(new Event('focus'));
    await until(() => list.mock.calls.length > beforeIssues, 'reloaded on issue change');

    const api2 = setupHub('normal');
    const read2 = api2.dataset.bind(api2);
    let hold: Promise<void> | null = null;
    vi.spyOn(api2, 'dataset').mockImplementation(async (id: string) => (hold && (await hold), read2(id)));
    const issues2 = vi.spyOn(api2, 'datasetIssues');
    const { target: t2 } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', t2) && issues2.mock.calls.length === 1, 'initial check');
    const gate = deferred();
    hold = gate.promise;
    window.dispatchEvent(new Event('focus'));
    await settle();
    expect(issues2).toHaveBeenCalledTimes(1);
    gate.resolve();
    await until(() => issues2.mock.calls.length === 2, 'second check');
  });

  it('closes vanished inspector images on focus and preserves page across transient offline refreshes', async () => {
    const { total } = await api.datasetImages('ds_shapes', { offset: 0, limit: 1 });
    const last = (await api.datasetImages('ds_shapes', { offset: total - 1, limit: 1 })).images[0]!;
    const [read, list] = [api.dataset.bind(api), api.datasetImages.bind(api)];
    let gone = false;
    vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => {
      const d = await read(id);
      return gone ? { ...d, splits: { ...d.splits, test: d.splits.test - 1 } } : d;
    });
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, qOpts) => {
      const page = await list(id, qOpts);
      return gone ? { total: page.total - 1, images: page.images.filter((im) => im.id !== last.id) } : page;
    });
    const info = vi.spyOn(toast, 'info');
    open(`/datasets/ds_shapes?image=${last.id}`);
    await until(() => q('dialog.insp')?.textContent?.includes(last.file.split('/').pop()!), 'image');
    gone = true;
    window.dispatchEvent(new Event('focus'));
    await until(() => info.mock.calls.length > 0, 'note');
    expect(info).toHaveBeenCalledWith('Image not in this view', `${last.id} does not match the current filters, or is no longer in the folder.`);
    await until(() => !hash().includes('image='), 'inspector closed');

    // Offline network error preserves current page.
    const offApi = setupHub('normal');
    const readOff = offApi.dataset.bind(offApi);
    let offline = false;
    const offSpy = vi.spyOn(offApi, 'dataset').mockImplementation(async (id: string) => (offline ? Promise.reject(new TypeError('Failed to fetch')) : readOff(id)));
    const { target: tOff } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', tOff), 'grid');
    const before = offSpy.mock.calls.length;
    offline = true;
    window.dispatchEvent(new Event('focus'));
    await until(() => offSpy.mock.calls.length > before, 'refresh');
    await settle();
    expect([Boolean(q('[data-i="0"]', tOff)), tOff.textContent?.includes('Could not load this dataset')]).toEqual([true, false]);
  });

  it.each([
    ['folder missing', () => new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone"), 'Folder missing', false],
    ['dataset removed', () => new ApiError(404, 'dataset_not_found', "no dataset 'ds_shapes'"), 'Dataset not found', true],
    ['folder invalid', () => new ApiError(400, 'invalid_dataset', 'data.yaml: expected a mapping'), 'Could not load this dataset', true],
  ] as const)('handles %s while open on focus refresh', async (_label, makeErr, expectedText, hideTrain) => {
    const read = api.dataset.bind(api);
    let fail = false;
    vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => (fail ? Promise.reject(makeErr()) : read(id)));
    const { target } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', target), 'grid');
    fail = true;
    window.dispatchEvent(new Event('focus'));
    await until(() => target.textContent?.includes(expectedText), expectedText);
    expect(q('[data-i="0"]', target)).toBeNull();
    if (hideTrain) expect(target.textContent).not.toContain('Train on this dataset');
  });
});

describe('Dataset page history, class chips, focus, and navigation guard', () => {
  it('manages inspector & filter history, toggles class chips with focus return, jumps to Stats, and guards held nav', async () => {
    const { target } = open('/datasets/ds_shapes');
    const cell = await until(() => q<HTMLElement>('[data-i="3"]', target), 'grid');
    const depth = history.length;
    cell.click();
    await until(() => hash().includes('image='), 'image URL');
    expect(history.length).toBe(depth + 1);
    const back = vi.spyOn(history, 'back');
    q('dialog.insp')!.dispatchEvent(new Event('close'));
    expect(back).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/ds_shapes', 'grid again');

    // Back -> Forward preserves grid-originated close behavior without replaceState.
    back.mockClear();
    q<HTMLElement>('[data-i="2"]', target)!.click();
    await until(() => hash().includes('image='), 'image 2 URL');
    history.back();
    await until(() => hash() === '#/datasets/ds_shapes', 'after Back');
    history.forward();
    await until(() => hash().includes('image=') && q('dialog.insp'), 'after Forward');
    back.mockClear();
    const replace = vi.spyOn(history, 'replaceState');
    q('dialog.insp')!.dispatchEvent(new Event('close'));
    expect([back.mock.calls.length, replace.mock.calls.length]).toEqual([1, 0]);
    await until(() => hash() === '#/datasets/ds_shapes', 'grid again 2');

    // Deep-linked inspector replaces on close; first filter pushes once and Clear goes back.
    open('/datasets/ds_shapes?image=1');
    await until(() => q('dialog.insp'), 'deep-link inspector');
    back.mockClear();
    q('dialog.insp')!.dispatchEvent(new Event('close'));
    expect(back).not.toHaveBeenCalled();
    await until(() => hash() === '#/datasets/ds_shapes', 'replaced');

    const { target: tF } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', tF), 'grid for filter');
    const d2 = history.length;
    const pick = (label: string) => qa<HTMLButtonElement>('.ds-toolbar button', tF).find((b) => b.textContent?.startsWith(label))!;
    pick('Val').click(); await until(() => hash().includes('split=val'), 'val');
    pick('Train').click(); await until(() => hash().includes('split=train'), 'train');
    expect(history.length).toBe(d2 + 1);
    back.mockClear();
    q<HTMLButtonElement>('button[aria-label="Clear filters"]', tF)!.click();
    expect(back).toHaveBeenCalledOnce();
    await until(() => hash() === '#/datasets/ds_shapes', 'unfiltered');

    // Class chips toggle, empty/toolbar Clear returns focus to class picker, Stats link focuses #ds-tab-stats.
    const readImages = api.datasetImages.bind(api);
    let emptyClass: number | null = null;
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, qOpts) =>
      emptyClass !== null && qOpts?.class === emptyClass ? { total: 0, images: [] } : readImages(id, qOpts),
    );
    const { target: tCh } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', tCh), 'grid');
    const chips = qa<HTMLButtonElement>('.class-strip button.chip', tCh);
    expect(chips.length).toBeGreaterThan(0);
    chips[0]!.click();
    await until(() => router.route.query.get('class') !== null, 'class set');
    const selectedClass = Number(router.route.query.get('class'));
    expect(chips[0]!.getAttribute('aria-pressed')).toBe('true');
    chips[0]!.click();
    await until(() => router.route.query.get('class') === null, 'class cleared');
    expect(chips[0]!.getAttribute('aria-pressed')).toBe('false');
    emptyClass = selectedClass;
    chips[0]!.click();
    const clearBtn = await until(() => qa<HTMLButtonElement>('.empty button', tCh).find((b) => b.textContent?.includes('Clear filters')), 'empty Clear');
    clearBtn.focus(); clearBtn.click();
    await until(() => router.route.query.get('class') === null, 'empty cleared');
    const chTrigger = q('.ds-toolbar .picker .trigger', tCh);
    expect(chTrigger).not.toBeNull();
    expect(document.activeElement).toBe(chTrigger);

    resetSubcase();
    stubDialogEnv();
    const { target: tTb } = open('/datasets/ds_shapes?class=0');
    const tbClear = await until(() => q<HTMLButtonElement>('button[aria-label="Clear filters"]', tTb), 'toolbar Clear');
    tbClear.focus();
    expect(document.activeElement).toBe(tbClear);
    tbClear.click();
    await until(() => router.route.query.get('class') === null, 'toolbar cleared');
    const tbTrigger = q('.ds-toolbar .picker .trigger', tTb);
    expect(tbTrigger).not.toBeNull();
    expect(q('button[aria-label="Clear filters"]', tTb)).toBeNull();
    expect(document.activeElement).toBe(tbTrigger);

    const { target: tStats } = open('/datasets/ds_shapes_hard');
    const statsBtn = await until(() => q<HTMLButtonElement>('[data-dataset-insights] .stats-link', tStats), 'Stats button');
    statsBtn.focus(); statsBtn.click();
    await until(() => router.route.query.get('tab') === 'stats' && document.activeElement?.id === 'ds-tab-stats', 'stats tab focused');

    // Async missing-image callback after router.location moved away does not hijack navigation.
    const gate = deferred();
    vi.spyOn(api, 'datasetImages').mockImplementation(async () => (await gate.promise, { total: 0, images: [] }));
    const info = vi.spyOn(toast, 'info');
    onTeardown(router.holdWhile((to) => to.name === 'runs'));
    const { target: tHold } = open('/datasets/ds_shapes?image=img_missing');
    await until(() => q('h1', tHold), 'dataset loaded');
    router.go('/runs');
    expect(router.location.path).toBe('/runs');
    gate.resolve();
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect([router.location.path, info.mock.calls.length]).toEqual(['/runs', 0]);

    // Registered dataset whose folder is gone says folder missing and offers Remove from FOLO.
    const apiGone = new MockApi('normal', 0);
    vi.spyOn(apiGone, 'dataset').mockRejectedValue(
      new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone: 'D:/data/shapes' does not exist", undefined, 'GET /api/datasets/ds_shapes'),
    );
    const { target: tGone } = openRoute('/datasets/ds_shapes', () => <Dataset />, { api: apiGone });
    await until(() => qa('a, button', tGone).some((b) => b.textContent?.trim() === 'Remove from FOLO'), 'folder-missing');
    expect([tGone.textContent?.includes('Folder missing'), tGone.textContent?.includes('deleted or the link is wrong'), tGone.textContent?.includes('Dataset not found')]).toEqual([true, false, false]);
  });
});
