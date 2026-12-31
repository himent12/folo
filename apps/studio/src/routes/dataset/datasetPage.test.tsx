// @vitest-environment happy-dom
// Consolidated Dataset page & component tests: page lifecycle/refresh/history/chips, toolbar controls, DatasetInsights & CLI curation, IssueList, StatsTab, RemoveDialog, ImageGrid, and Inspector.
import { flush as flushSync, signal, tick } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from '../../../framework/testing';
import { type Api, ApiError, hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Run, Split } from '$lib/api/types';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Dataset from '../Dataset';
import { btn, onTeardown, openRoute, readSource, resetSubcase, settle, setupHub, stubDialogEnv, teardownRoute, textOf } from '../routeTestHarness.testing';
import { RemoveDialog } from './DatasetCurateCli';
import ImageGrid, { frameBatch, ImagePager } from './ImageGrid';
import Inspector from './Inspector';
import StatsTab, { DatasetInsights, IssueList } from './StatsTab';
import {
  button, captureDownloads, clearToasts, click, deferred, makeDataset, makePagedApi, makeStats,
  pressKey, q, qa, radio, stubClientSize, stubClipboard, until, useDatasetDom,
} from './testHelpers';
import { ClassFilterStrip, ClassPicker, DisplayMenu } from './ToolbarControls';

const DS = makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'nut', 'washer', 'rivet'], splits: { train: 800, val: 160, test: 40 } });
const CLEAN_ST = makeStats({ boxes: 1600, class_counts: [420, 410, 390, 380], box_size_hist: { edges: [0, 0.05, 1], counts: [20, 1580] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 400, 600] } });
const mockRun = (name: string, status: Run['status'], dataset_id: string) => ({ name, status, config: { dataset_id } }) as Run;
const watchWinEsc = (env: ReturnType<typeof useDatasetDom>) => {
  const spy = vi.fn(), onWin = (e: KeyboardEvent) => e.key === 'Escape' && spy(e);
  window.addEventListener('keydown', onWin); env.onCleanup(() => window.removeEventListener('keydown', onWin));
  return spy;
};

describe('Dataset page: trainability, focus refresh, history, chips, and missing-folder states', () => {
  let api: MockApi;
  beforeEach(() => { stubDialogEnv(); api = setupHub('normal'); });
  afterEach(teardownRoute);
  const open = (path: string) => openRoute(path, () => <Dataset />);
  const hash = () => decodeURIComponent(location.hash);

  it.each([0, 500])('retries a filtered image link after a failed read at offset %i', async (offset) => {
    const ds = 'ds_shapes_hard', read = api.datasetImages.bind(api);
    const { images: [image] } = await read(ds, { split: 'train', class: 0, offset: 732, limit: 1 });
    const path = `/datasets/${ds}?class=0&split=train&image=${image!.id}`, scans: number[] = []; let fail = true;
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, query) => {
      if (query.limit === 500) scans.push(query.offset!);
      if (fail && query.offset === offset) throw new Error('Page unavailable');
      return read(id, query);
    });
    const info = vi.spyOn(toast, 'info'), { target } = open(path);
    const dialog = await until(() => q<HTMLDialogElement>('dialog.insp[open]', target), 'image dialog');
    await until(() => q('.err[role="alert"]', dialog), 'lookup error');
    expect([dialog.textContent?.includes('Page unavailable'), dialog.textContent?.includes('Loading'), hash()]).toEqual([true, false, `#${path}`]);
    fail = false; click(btn(dialog, 'Retry'));
    await until(() => dialog.textContent?.includes(image!.id), 'requested image');
    expect([q('.err[role="alert"]', dialog), q('.pos', dialog).getAttribute('aria-label'), scans, hash(), info.mock.calls.length]).toEqual([null, expect.stringMatching(/^Image 733 of /), offset === 0 ? [0, 500] : [0, 500, 500], `#${path}`, 0]);
  });

  it.each(['Back', 'Close', 'filter', 'dataset'])('ignores late scan results after %s during Retry', async (action) => {
    const grid = '/datasets/ds_shapes?class=0', link = `${grid}&image=img_732`, gate = deferred(), info = vi.spyOn(toast, 'info'), pages = makePagedApi();
    let attempts = 0, pending: AbortSignal | undefined;
    vi.spyOn(api as Api, 'datasetImages').mockImplementation(async (id, query, signal) => {
      if (id !== 'ds_shapes' || query.class !== 0 || query.offset !== 500) return pages.datasetImages(id, query);
      if (++attempts === 1) throw new Error('Page unavailable');
      pending = signal; await gate.promise;
      if (action === 'filter' || action === 'Back') throw new Error('Late error');
      return { total: 500, images: [] };
    });
    vi.spyOn(api, 'imageUrl').mockResolvedValue('data:,');
    const { target } = open(grid); await until(() => q('[data-i="0"]', target), 'grid'); router.go(link);
    const dialog = await until(() => q<HTMLDialogElement>('dialog.insp[open]', target), 'image dialog');
    click(await until(() => button('Retry', dialog), 'retry'));
    await until(() => attempts === 2, 'retry in flight'); expect(dialog.textContent).toContain('Loading');
    const next = action === 'filter' ? '/datasets/ds_shapes?class=1&image=img_732' : action === 'dataset' ? '/datasets/ds_fasteners?class=0&image=img_732' : grid;
    if (action === 'Back') history.back(); else if (action === 'Close') click(q('button[aria-label="Close"]', dialog)); else router.go(next);
    await until(() => hash() === `#${next}` && (next === grid ? !q('dialog.insp[open]', target) : q('dialog.insp[open]', target)?.textContent?.includes('img_732')), 'new view');
    expect(pending?.aborted).toBe(true); gate.resolve(); await settle();
    expect([hash(), !!q('dialog.insp[open]', target), q('dialog.insp .err[role="alert"]', target), info.mock.calls.length]).toEqual([`#${next}`, next !== grid, null, 0]);
  });

  it('gates Train on train split, shows format tag/tab counts, refreshes on focus/visibilitychange, and handles vanished images & offline errors', async () => {
    const read = api.dataset.bind(api), spy = vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => ({ ...(await read(id)), splits: { train: 0, val: 0, test: 72 } }));
    const { target } = open('/datasets/ds_shapes');
    expect((await until(() => q('.no-train', target), 'notice')).textContent).toContain('No training images: all 72 images are in the test split.');
    const train = btn(target, /Train on this dataset/);
    expect([train.disabled, document.getElementById(train.getAttribute('aria-describedby')!)?.textContent]).toEqual([true, 'No training images in this dataset']);
    spy.mockRestore();

    const { target: tOk } = open('/datasets/ds_shapes'), link = await until(() => qa<HTMLAnchorElement>('a', tOk).find((a) => a.textContent?.includes('Train on this dataset')), 'Train link');
    expect([link.getAttribute('href'), q('.no-train', tOk)]).toEqual(['#/runs/new?dataset=ds_shapes', null]);

    const ds = await api.dataset('ds_shapes_hard'), { target: tHard } = open('/datasets/ds_shapes_hard');
    expect((await until(() => q('.page header .title-line .badge-slot', tHard), 'format tag')).textContent).toBe(ds.format);
    expect(q('.page header .sub', tHard)?.textContent).not.toContain(ds.format);
    const tabs = await until(() => { const t = qa('[role="tab"]', tHard).map(textOf); return t.length === 2 && /findings?$/.test(t[1] ?? '') ? t : null; }, 'tabs with findings');
    expect([tabs[0]!.includes('5,000'), /^Images ?[\d,]+$/.test(tabs[0]!), /^Statistics ?· \d+ findings?$/.test(tabs[1]!)]).toEqual([true, true, true]);

    let [trainCount, answered]: [number | null, number] = [null, 0];
    const one = vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => { const d = await read(id); answered++; return trainCount === null ? d : { ...d, splits: { ...d.splits, train: trainCount } }; });
    const list = vi.spyOn(api, 'datasetImages'), { target: tRef } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', tRef), 'grid'); expect(q('header', tRef)?.textContent).not.toContain('7 train');
    const reads = list.mock.calls.length; window.dispatchEvent(new Event('focus'));
    expect(one).toHaveBeenCalledTimes(2); await until(() => answered === 2, 'second answer'); await settle(); expect(list.mock.calls.length).toBe(reads);
    trainCount = 7; document.dispatchEvent(new Event('visibilitychange')); expect(one).toHaveBeenCalledTimes(3);
    await until(() => q('header', tRef)?.textContent?.includes('7 train') && list.mock.calls.length > reads, 'reloaded');

    const readIssues = api.datasetIssues.bind(api); let extraErr = 0;
    vi.spyOn(api, 'datasetIssues').mockImplementation(async (id, qOpts) => { const res = await readIssues(id, qOpts); return extraErr && res.counts ? { ...res, counts: { ...res.counts, error: res.counts.error + extraErr } } : res; });
    const beforeIssues = list.mock.calls.length; extraErr = 1; window.dispatchEvent(new Event('focus'));
    await until(() => list.mock.calls.length > beforeIssues, 'reloaded on issue change');

    const api2 = setupHub('normal'), read2 = api2.dataset.bind(api2); let hold: Promise<void> | null = null;
    vi.spyOn(api2, 'dataset').mockImplementation(async (id: string) => (hold && (await hold), read2(id)));
    const issues2 = vi.spyOn(api2, 'datasetIssues'), { target: t2 } = open('/datasets/ds_shapes');
    await until(() => q('[data-i="0"]', t2) && issues2.mock.calls.length === 1, 'initial check');
    const gate = deferred(); hold = gate.promise; window.dispatchEvent(new Event('focus')); await settle(); expect(issues2).toHaveBeenCalledTimes(1);
    gate.resolve(); await until(() => issues2.mock.calls.length === 2, 'second check');

    const api3 = setupHub('normal'), { total } = await api3.datasetImages('ds_shapes', { offset: 0, limit: 1 }), last = (await api3.datasetImages('ds_shapes', { offset: total - 1, limit: 1 })).images[0]!;
    const [read3, list3] = [api3.dataset.bind(api3), api3.datasetImages.bind(api3)]; let gone = false;
    vi.spyOn(api3, 'dataset').mockImplementation(async (id: string) => { const d = await read3(id); return gone ? { ...d, splits: { ...d.splits, test: d.splits.test - 1 } } : d; });
    vi.spyOn(api3, 'datasetImages').mockImplementation(async (id, qOpts) => { const p = await list3(id, qOpts); return gone ? { total: p.total - 1, images: p.images.filter((im) => im.id !== last.id) } : p; });
    const info = vi.spyOn(toast, 'info'); open(`/datasets/ds_shapes?image=${last.id}`);
    await until(() => q('dialog.insp')?.textContent?.includes(last.file.split('/').pop()!), 'image');
    gone = true; window.dispatchEvent(new Event('focus')); await until(() => info.mock.calls.length > 0, 'note');
    expect(info).toHaveBeenCalledWith('Image not in this view', `${last.id} does not match the current filters, or is no longer in the folder.`);
    await until(() => !hash().includes('image='), 'inspector closed');

    const offApi = setupHub('normal'), readOff = offApi.dataset.bind(offApi); let offline = false;
    const offSpy = vi.spyOn(offApi, 'dataset').mockImplementation(async (id: string) => (offline ? Promise.reject(new TypeError('Failed to fetch')) : readOff(id)));
    const { target: tOff } = open('/datasets/ds_shapes'); await until(() => q('[data-i="0"]', tOff), 'grid');
    const before = offSpy.mock.calls.length; offline = true; window.dispatchEvent(new Event('focus')); await until(() => offSpy.mock.calls.length > before, 'refresh'); await settle();
    expect([Boolean(q('[data-i="0"]', tOff)), tOff.textContent?.includes('Could not load this dataset')]).toEqual([true, false]);
  });

  it.each([
    ['folder missing', () => new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone"), 'Folder missing', false],
    ['dataset removed', () => new ApiError(404, 'dataset_not_found', "no dataset 'ds_shapes'"), 'Dataset not found', true],
    ['folder invalid', () => new ApiError(400, 'invalid_dataset', 'data.yaml: expected a mapping'), 'Could not load this dataset', true],
  ] as const)('handles %s while open on focus refresh', async (_label, makeErr, expectedText, hideTrain) => {
    const read = api.dataset.bind(api); let fail = false;
    vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => (fail ? Promise.reject(makeErr()) : read(id)));
    const { target } = open('/datasets/ds_shapes'); await until(() => q('[data-i="0"]', target), 'grid');
    fail = true; window.dispatchEvent(new Event('focus')); await until(() => target.textContent?.includes(expectedText), expectedText);
    expect(q('[data-i="0"]', target)).toBeNull();
    if (hideTrain) expect(target.textContent).not.toContain('Train on this dataset');
  });

  it('manages inspector/filter history, class chip focus return, Stats tab jump, held nav, and missing-folder Remove', async () => {
    const { target } = open('/datasets/ds_shapes'), cell = await until(() => q<HTMLElement>('[data-i="3"]', target), 'grid'), depth = history.length;
    cell.click(); await until(() => hash().includes('image='), 'image URL'); expect(history.length).toBe(depth + 1);
    const back = vi.spyOn(history, 'back'); q('dialog.insp')!.dispatchEvent(new Event('close'));
    expect(back).toHaveBeenCalledOnce(); await until(() => hash() === '#/datasets/ds_shapes', 'grid again');

    back.mockClear(); q<HTMLElement>('[data-i="2"]', target)!.click(); await until(() => hash().includes('image='), 'image 2 URL');
    history.back(); await until(() => hash() === '#/datasets/ds_shapes', 'after Back');
    history.forward(); await until(() => hash().includes('image=') && q('dialog.insp'), 'after Forward');
    back.mockClear(); const replace = vi.spyOn(history, 'replaceState'); q('dialog.insp')!.dispatchEvent(new Event('close'));
    expect([back.mock.calls.length, replace.mock.calls.length]).toEqual([1, 0]); await until(() => hash() === '#/datasets/ds_shapes', 'grid again 2');

    open('/datasets/ds_shapes?image=1'); await until(() => q('dialog.insp'), 'deep-link inspector'); back.mockClear();
    q('dialog.insp')!.dispatchEvent(new Event('close')); expect(back).not.toHaveBeenCalled(); await until(() => hash() === '#/datasets/ds_shapes', 'replaced');

    const { target: tF } = open('/datasets/ds_shapes'); await until(() => q('[data-i="0"]', tF), 'grid for filter');
    const d2 = history.length, pick = (label: string) => qa<HTMLButtonElement>('.ds-toolbar button', tF).find((b) => b.textContent?.startsWith(label))!;
    pick('Val').click(); await until(() => hash().includes('split=val'), 'val');
    pick('Train').click(); await until(() => hash().includes('split=train'), 'train'); expect(history.length).toBe(d2 + 1);
    back.mockClear(); q<HTMLButtonElement>('button[aria-label="Clear filters"]', tF)!.click(); expect(back).toHaveBeenCalledOnce(); await until(() => hash() === '#/datasets/ds_shapes', 'unfiltered');

    const readImages = api.datasetImages.bind(api); let emptyClass: number | null = null;
    vi.spyOn(api, 'datasetImages').mockImplementation(async (id, qOpts) => emptyClass !== null && qOpts?.class === emptyClass ? { total: 0, images: [] } : readImages(id, qOpts));
    const { target: tCh } = open('/datasets/ds_shapes'); await until(() => q('[data-i="0"]', tCh), 'grid');
    const chips = qa<HTMLButtonElement>('.class-strip button.chip', tCh); expect(chips.length).toBeGreaterThan(0);
    chips[0]!.click(); await until(() => router.route.query.get('class') !== null, 'class set');
    const selectedClass = Number(router.route.query.get('class')); expect(chips[0]!.getAttribute('aria-pressed')).toBe('true');
    chips[0]!.click(); await until(() => router.route.query.get('class') === null, 'class cleared'); expect(chips[0]!.getAttribute('aria-pressed')).toBe('false');
    emptyClass = selectedClass; chips[0]!.click();
    const clearBtn = await until(() => qa<HTMLButtonElement>('.empty button', tCh).find((b) => b.textContent?.includes('Clear filters')), 'empty Clear');
    clearBtn.focus(); clearBtn.click(); await until(() => router.route.query.get('class') === null, 'empty cleared');
    const chTrigger = q('.ds-toolbar .picker .trigger', tCh); expect([Boolean(chTrigger), document.activeElement === chTrigger]).toEqual([true, true]);

    resetSubcase(); stubDialogEnv();
    const { target: tTb } = open('/datasets/ds_shapes?class=0'), tbClear = await until(() => q<HTMLButtonElement>('button[aria-label="Clear filters"]', tTb), 'toolbar Clear');
    tbClear.focus(); expect(document.activeElement).toBe(tbClear); tbClear.click();
    await until(() => router.route.query.get('class') === null, 'toolbar cleared');
    const tbTrigger = q('.ds-toolbar .picker .trigger', tTb); expect([Boolean(tbTrigger), q('button[aria-label="Clear filters"]', tTb), document.activeElement === tbTrigger]).toEqual([true, null, true]);

    const { target: tStats } = open('/datasets/ds_shapes_hard'), statsBtn = await until(() => q<HTMLButtonElement>('[data-dataset-insights] .stats-link', tStats), 'Stats button');
    statsBtn.focus(); statsBtn.click(); await until(() => router.route.query.get('tab') === 'stats' && document.activeElement?.id === 'ds-tab-stats', 'stats tab focused');

    const gate = deferred(); vi.spyOn(api, 'datasetImages').mockImplementation(async () => (await gate.promise, { total: 0, images: [] }));
    const info = vi.spyOn(toast, 'info'); onTeardown(router.holdWhile((to) => to.name === 'runs'));
    const { target: tHold } = open('/datasets/ds_shapes?image=img_missing'); await until(() => q('h1', tHold), 'dataset loaded');
    router.go('/runs'); expect(router.location.path).toBe('/runs'); gate.resolve(); await new Promise((r) => setTimeout(r, 20)); flushSync();
    expect([router.location.path, info.mock.calls.length]).toEqual(['/runs', 0]);

    const apiGone = new MockApi('normal', 0);
    vi.spyOn(apiGone, 'dataset').mockRejectedValue(new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone: 'D:/data/shapes' does not exist", undefined, 'GET /api/datasets/ds_shapes'));
    const { target: tGone } = openRoute('/datasets/ds_shapes', () => <Dataset />, { api: apiGone });
    await until(() => qa('a, button', tGone).some((b) => b.textContent?.trim() === 'Remove from FOLO'), 'folder-missing');
    expect([tGone.textContent?.includes('Folder missing'), tGone.textContent?.includes('deleted or the link is wrong'), tGone.textContent?.includes('Dataset not found')]).toEqual([true, false, false]);
  });
});

describe('Dataset toolbar controls, Insights/CLI, IssueList, StatsTab, RemoveDialog & Inspector', () => {
  const env = useDatasetDom();

  it('keeps the train, validation and test counts together in the Statistics summary after a refresh', () => {
    const splits = signal(DS.splits);
    env.mount(() => <StatsTab dataset={{ ...DS, splits: splits.get() }} stats={CLEAN_ST} onclass={() => {}} />);
    const summary = () => q('.kpis [data-fact] .wide', env.target).textContent?.replace(/\s+/g, ' ').trim();
    expect(summary()).toBe('800 train · 160 val · 40 test');
    splits.set({ train: 1_212_100, val: 102_400, test: 50_500 }); flushSync();
    expect(summary()).toBe('1,212,100 train · 102,400 val · 50,500 test');
    expect(q('.kpis [data-fact] .narrow', env.target).textContent).toBe('4 classes');
  });

  it('drives ClassFilterStrip, ClassPicker type-ahead/Escape/focus, and DisplayMenu Escape', async () => {
    const active = signal<number | undefined>(undefined), onchange = vi.fn((c: number | undefined) => active.set(c));
    env.mount(() => <ClassFilterStrip classes={['circle', 'square', 'triangle', 'star']} counts={[40, 120, 0, 15]} value={active.get()} onchange={onchange} limit={2} />);
    const chips = () => qa<HTMLButtonElement>('button.chip', env.target);
    expect([q('.class-strip', env.target).hasAttribute('data-scrolls'), chips().map((b) => b.querySelector('.cname')?.textContent), chips()[0]!.hasAttribute('aria-label'), chips()[0]!.textContent]).toEqual([true, ['square', 'circle'], false, expect.stringMatching(/square.*120.*boxes/s)]);
    click(chips()[0]!); expect([onchange.mock.calls.at(-1)?.[0], chips()[0]!.getAttribute('aria-pressed'), chips()[0]!.classList.contains('active')]).toEqual([1, 'true', true]);
    click(chips()[0]!); expect([onchange.mock.calls.at(-1)?.[0], chips()[0]!.getAttribute('aria-pressed')]).toEqual([undefined, 'false']);
    const more = q<HTMLButtonElement>('button.more-btn', env.target); expect(more.textContent?.trim()).toBe('+2 more');
    click(more); expect([chips().map((b) => b.querySelector('.cname')?.textContent), chips()[3]!.classList.contains('absent'), more.textContent?.trim()]).toEqual([['square', 'circle', 'star', 'triangle'], true, 'Show fewer']);

    env.resetSubcase();
    const trigger = () => q<HTMLButtonElement>('button[aria-haspopup="listbox"]', env.target);
    env.open(ClassPicker, { classes: ['circle', 'square'], counts: [1441, 1], value: undefined, onchange: () => {} }); click(trigger());
    expect(qa('[role="option"]', env.target).map((o) => o.querySelector('.n')!.textContent!.trim())).toEqual(['boxes', '1,441 boxes', '1 box']);

    env.open(ClassPicker, { classes: ['person', 'tie', 'tennis racket', 'toaster', 'toothbrush', 'teddy bear'], value: undefined, onchange: () => {} }); click(trigger());
    const list = () => q<HTMLElement>('[role="listbox"]', env.target), focused = () => document.activeElement?.querySelector('.name')?.textContent;
    vi.useFakeTimers({ toFake: ['Date'] }); env.onCleanup(() => void vi.useRealTimers());
    pressKey(list(), 't'); expect(focused()).toBe('tie'); pressKey(list(), 'o'); pressKey(list(), 'o'); expect(focused()).toBe('toothbrush');
    for (const want of ['teddy bear', 'tie', 'tennis racket']) { vi.advanceTimersByTime(1500); pressKey(list(), 't'); expect(focused()).toBe(want); }
    vi.advanceTimersByTime(1500); expect([pressKey(list(), 'p', { isComposing: true }).defaultPrevented, focused()]).toEqual([false, 'tennis racket']);
    pressKey(list(), 't'); pressKey(list(), 'Escape'); click(trigger()); pressKey(list(), 'p'); expect(focused()).toBe('person');

    env.resetSubcase();
    const outside = document.body.appendChild(document.createElement('button')); env.onCleanup(() => outside.remove());
    env.open(ClassPicker, { classes: ['circle', 'square'], value: undefined, onchange: () => {} });
    const winEsc = watchWinEsc(env); trigger().focus(); pressKey(trigger(), 'ArrowDown'); await tick(); expect(q('[role="listbox"]', env.target)).not.toBeNull();
    trigger().focus(); pressKey(trigger(), 'ArrowDown'); expect(document.activeElement?.getAttribute('role')).toBe('option');
    trigger().focus(); pressKey(trigger(), 'Escape'); expect([q('[role="listbox"]', env.target), winEsc.mock.calls.length, document.activeElement]).toEqual([null, 0, trigger()]);
    click(trigger()); await tick(); q('.picker', env.target).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outside })); flushSync(); expect(q('[role="listbox"]', env.target)).toBeNull();
    outside.focus(); click(trigger()); env.unmount(); outside.focus(); await tick(); expect(document.activeElement).toBe(outside);

    env.resetSubcase();
    const dmEsc = watchWinEsc(env); env.open(DisplayMenu, { boxes: true, density: 'm', onboxes: () => {}, ondensity: () => {} });
    const dmTrigger = q<HTMLButtonElement>('button.trigger', env.target);
    for (const fromTrigger of [false, true]) {
      click(dmTrigger); await tick(); const pop = q('.pop', env.target); expect([dmTrigger.getAttribute('aria-expanded'), !!pop]).toEqual(['true', true]);
      if (fromTrigger) dmTrigger.focus(); pressKey(fromTrigger ? dmTrigger : pop, 'Escape');
      expect([dmTrigger.getAttribute('aria-expanded'), dmEsc.mock.calls.length, document.activeElement]).toEqual(['false', 0, dmTrigger]);
    }

    const toolbarCss = readSource('src/routes/dataset/ToolbarControls.tsx');
    const datasetCss = readSource('src/routes/Dataset.tsx');
    expect(toolbarCss).toMatch(/\.picker\.block\s+\.trigger\s*\{[^}]*min-width:\s*0/);
    expect(datasetCss).toMatch(/\.ds-toolbar\.phone\s+:global\(\.picker\)\s*\{[^}]*position:\s*static/);
    expect(datasetCss).toMatch(/\.ds-toolbar\.phone\s+:global\(\.picker\s+\.list\)\s*\{[^}]*left:\s*var\(--space-4\)[^}]*right:\s*var\(--space-4\)/);
  });

  it('renders DatasetInsights, CLI curation, IssueList, StatsTab exports, and RemoveDialog guards', async () => {
    const activeClass = signal<number | undefined>(undefined), activeSplit = signal<'all' | Split>('all');
    const onSelectClass = vi.fn((c: number | undefined) => activeClass.set(c)), onSelectSplit = vi.fn((s: 'all' | Split) => activeSplit.set(s)), onOpenStats = vi.fn();
    const root = () => q('[data-dataset-insights]', env.target);
    env.mount(() => <DatasetInsights dataset={DS} activeClass={activeClass.get()} activeSplit={activeSplit.get()} stats={makeStats({ boxes: 1450, empty_images: 140, broken_labels: 2, class_counts: [900, 400, 110, 40], box_size_hist: { edges: [0, 0.05, 1], counts: [220, 1230] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } })} counts={{ error: 2, warning: 5, info: 140, by_kind: {} }} onSelectClass={onSelectClass} onSelectSplit={onSelectSplit} onOpenStats={onOpenStats} />);
    for (const s of ['22.5× class imbalance', 'bolt', 'rivet', '2 broken', '140 empty (14%)', '15% tiny', '5 warnings']) expect(root().textContent).toContain(s);
    const jumpBtn = q<HTMLButtonElement>('[data-inspect-rarest]', env.target); expect(jumpBtn.textContent).toContain('Inspect rarest: rivet');
    click(jumpBtn); expect([onSelectClass.mock.calls.at(-1)?.[0], jumpBtn.getAttribute('aria-pressed')]).toEqual([3, 'true']);
    click(jumpBtn); expect(onSelectClass).toHaveBeenLastCalledWith(undefined);
    const valPill = qa<HTMLButtonElement>('.spill', env.target).find((b) => b.textContent?.includes('val'))!;
    click(valPill); expect(onSelectSplit).toHaveBeenLastCalledWith('val'); click(valPill); expect(onSelectSplit).toHaveBeenLastCalledWith('all');
    click(q<HTMLButtonElement>('.stats-link', env.target)); expect(onOpenStats).toHaveBeenCalledTimes(1);

    const baseProps = { activeClass: undefined, activeSplit: 'all' as const, onSelectClass: () => {}, onSelectSplit: () => {}, onOpenStats: () => {} };
    env.open(DatasetInsights, { dataset: DS, stats: CLEAN_ST, ...baseProps }); expect([root().textContent?.includes('1.1× balanced'), root().textContent?.includes('Labels clean'), q('[data-empty-indicator]', env.target)]).toEqual([true, true, null]);
    env.open(DatasetInsights, { dataset: { ...DS, splits: { train: 5000, val: 0, test: 0 } }, stats: makeStats({ boxes: 10000, empty_images: 1, broken_labels: 3, class_counts: [2500, 2500, 2500, 2500], box_size_hist: { edges: [0, 0.05, 1], counts: [0, 10000] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [1, 0, 4999] } }), counts: { error: 5, warning: 0, info: 1, by_kind: { broken_label: 3, corrupt_image: 1, missing_image: 1 } }, ...baseProps });
    for (const s of ['3 broken', '2 unreadable', '1 empty (<1%)', 'no val']) expect(root().textContent).toContain(s);
    env.open(DatasetInsights, { dataset: { ...DS, splits: { train: 0, val: 0, test: 0 } }, stats: makeStats({ boxes: 0, class_counts: [0, 0, 0, 0], box_size_hist: { edges: [0, 1], counts: [0] }, boxes_per_image_hist: { edges: [0, 1], counts: [0] } }), ...baseProps }); expect(q('.split-bar', env.target)).toBeNull();
    env.open(DatasetInsights, { dataset: DS, stats: CLEAN_ST, counts: { error: 0, warning: 6, info: 0, by_kind: { duplicate_image: 3, duplicate_label: 1, clipped_box: 2 } }, ...baseProps });
    expect([q('[data-duplicate-images]', root()).textContent, q('[data-duplicate-labels]', root()).textContent, root().textContent]).toEqual([expect.stringContaining('3 duplicate images'), expect.stringContaining('1 duplicate label'), expect.stringContaining('2 other warnings')]);

    env.resetSubcase();
    const curDs = signal(makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'hex nut', '-washer'], splits: { train: 800, val: 160, test: 40 } }));
    const curSt = makeStats({ boxes: 1450, empty_images: 140, class_counts: [900, 400, 150], box_size_hist: { edges: [0, 0.05, 1], counts: [50, 1400] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } }), curCls = signal<number | undefined>(undefined);
    env.mount(() => <DatasetInsights dataset={curDs.get()} stats={curSt} activeClass={curCls.get()} activeSplit="all" onSelectClass={() => {}} onSelectSplit={() => {}} onOpenStats={() => {}} />);
    const toggle = q<HTMLButtonElement>('[data-curate-toggle]', env.target), cliLine = () => q('[data-dataset-curate-cli] pre.line', env.target)?.textContent;
    expect([toggle.getAttribute('aria-expanded'), q('[data-dataset-curate-cli]', env.target)]).toEqual(['false', null]); click(toggle);
    expect(cliLine()).toBe('folo dataset check D:/datasets/fasteners --perceptual --fix-dry-run');
    click(radio('Filter', q('[data-dataset-curate-cli]', env.target))!); curCls.set(1); flushSync();
    const expectedFilter = "folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --include-class 'hex nut' --drop-empty-images"; expect(cliLine()).toBe(expectedFilter);
    const write = stubClipboard(env); click(q<HTMLButtonElement>('[data-dataset-curate-cli] button[aria-label="Copy command"]', env.target)); await Promise.resolve();
    expect([write.mock.calls[0]?.[0], toast.items.at(-1)?.detail]).toEqual([expectedFilter, 'Replace <out_dir> before running this filter command.']);
    click(radio('Convert', q('[data-dataset-curate-cli]', env.target))!);
    expect(q('[role="radiogroup"][aria-label="Dataset curation command"]', env.target).classList.contains('wrap')).toBe(true);
    expect(q('[role="radiogroup"][aria-label="Target format"]', env.target).classList.contains('wrap')).toBe(true);
    click(radio('Export COCO', q('[data-dataset-curate-cli]', env.target))!); const exportOpts = q('[data-coco-export-options]', env.target);
    expect(q('[role="radiogroup"][aria-label="COCO image mode"]', exportOpts).classList.contains('wrap')).toBe(true);
    click(radio('Reference', exportOpts)!); click(q<HTMLButtonElement>('[role="switch"]', exportOpts));
    expect(cliLine()).toBe('folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images reference --pretty');
    curDs.set({ ...curDs.peek(), id: 'ds_other', name: 'other', splits: { train: 50, val: 0, test: 0 } }); flushSync(); expect(q('[data-dataset-curate-cli]', env.target)).toBeNull();

    env.resetSubcase();
    const rows = () => qa('li', env.target), radios = () => qa<HTMLButtonElement>('[role="radio"]', env.target);
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' }); await until(() => rows().length === 3, 'three errors');
    for (const li of rows()) expect(li.querySelector('.fix')?.textContent).toMatch(/delete line \d+$/);
    const sevCounts = await until(() => (radios()[0]?.querySelector('.meta') ? radios().map((b) => b.textContent?.replace(/\s+/g, '')) : null), 'counts');
    expect([sevCounts[0], sevCounts[1], qa('select option', env.target).map((o) => o.textContent).slice(1)]).toEqual(['Errors3', 'Warnings3', ['Broken label · 1', 'Class out of range · 1', 'Box out of range · 1']]);
    const read = vi.spyOn(env.api, 'datasetIssues'); click(radios()[1]!);
    await until(() => rows().length === 3 && rows().every((li) => /clip|remove this copy/.test(li.querySelector('.fix')?.textContent ?? '')), 'warnings');
    expect(read.mock.calls[0]?.[1]).toEqual({ severity: 'warning', offset: 0, limit: 1000 });
    click(radios()[2]!); await until(() => rows().length > 0 && rows()[0]?.querySelector('.msg')?.textContent === 'no boxes (a background image)', 'notes'); expect(q('.fix', env.target)).toBeNull();
    read.mockRestore(); const real = env.api.datasetIssues.bind(env.api);
    const legacy = vi.spyOn(env.api, 'datasetIssues').mockImplementation(async (id, qObj) => { const { counts: _, ...older } = await real(id, qObj); return qObj.severity && !qObj.kind ? (({ counts: _c, ...o }) => o)(await real(id, {})) : older; });
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' }); await until(() => rows().length === 3, 'legacy errors');
    expect([legacy.mock.calls.some(([, qObj]) => qObj.kind === 'broken_label'), radios()[0]?.querySelector('.meta')]).toEqual([true, null]);
    for (const [path, want] of [["D:/O'Brien/data", "folo dataset check 'D:/O''Brien/data' --fix-dry-run --json"], ['D:/My Datasets/$shapes', "folo dataset check 'D:/My Datasets/$shapes' --fix-dry-run --json"]] as const) {
      env.open(IssueList, { datasetId: 'ds_shapes_hard', path, severity: 'error' }); expect(q('pre code', env.target)?.textContent).toBe(want);
    }

    env.resetSubcase();
    const dataset = await env.api.dataset('ds_shapes_hard'), counts = (await env.api.datasetIssues('ds_shapes_hard', { limit: 1 })).counts;
    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, onclass: () => {} });
    const shows = qa<HTMLButtonElement>('button.haction', env.target); expect(shows).toHaveLength(3); click(shows[1]!);
    const ev = q(`#${shows[1]!.getAttribute('aria-controls')}`, env.target);
    expect([shows[1]!.getAttribute('aria-expanded'), ev?.matches('li.evidence'), ev?.querySelector('[role="radio"]')]).toEqual(['true', true, null]);
    click(shows[0]!); expect([qa('.evidence', env.target).length, shows[1]!.getAttribute('aria-expanded')]).toEqual([1, 'false']); await tick();
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Boxes per image', 'Classes']);
    env.open(StatsTab, { dataset, stats: { ...dataset.stats!, broken_labels: 0, empty_images: 0 }, onclass: () => {} });
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Empty images', 'Broken labels']);
    const clean = { ...dataset.stats!, broken_labels: 0, empty_images: 0, class_counts: dataset.stats!.class_counts.map(() => 1000), box_size_hist: { edges: [0, 0.05, 1], counts: [0, 6000] } };
    env.open(StatsTab, { dataset, stats: clean, onclass: () => {} }); expect([q('#ds-health', env.target), !!q('.kpis', env.target)]).toEqual([null, true]);

    let cleared = 0; const dl = captureDownloads(env);
    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, activeClass: 1, activeSplit: 'val', onclass: () => {}, onclearclass: () => void cleared++ });
    const details = q<HTMLDetailsElement>('#ds-health details', env.target); details.open = true; details.dispatchEvent(new Event('toggle')); flushSync();
    const activeBars = qa<HTMLButtonElement>('#ds-balance .bars button[aria-current="true"]', env.target);
    expect([q('#ds-health summary .h-count', env.target)?.textContent, qa('#ds-health summary .h-sev', env.target).length, activeBars.length, activeBars[0]!.querySelector('.cname')?.textContent]).toEqual([`${qa('.hitems > li', env.target).length} findings`, 0, 1, dataset.classes[1]]);
    click(q<HTMLButtonElement>('#ds-balance button.clear-cls', env.target));
    click(q<HTMLButtonElement>('[data-dataset-report-export="csv"]', env.target)); click(q<HTMLButtonElement>('[data-dataset-report-export="json"]', env.target));
    expect([cleared, dl.clickSpy.mock.calls.length, dl.raw.length]).toEqual([1, 2, 2]);
    click(q<HTMLButtonElement>('[data-stats-curate-toggle]', env.target)); click(radio('Convert', q('[data-dataset-curate-cli]', env.target))!);
    expect(q('[data-dataset-curate-cli] pre.line', env.target)?.textContent).toContain('folo dataset convert');

    env.resetSubcase();
    const synthDs = { id: 'ds_x', name: 'shapes-synth', path: 'D:/folo/datasets/shapes-synth', splits: { train: 800, val: 200, test: 0 } }, userDs = { id: 'ds_x', name: 'cells', path: 'D:/data/cells' };
    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('a', 'completed', 'ds_x'), mockRun('b', 'running', 'ds_x'), mockRun('c', 'completed', 'ds_other')]);
    env.open(RemoveDialog, { open: true, dataset: userDs }); await until(() => q('dialog')?.textContent?.includes('2 runs trained on it.'), 'run impact');
    expect([q('dialog').textContent?.includes('b is training or queued on it now: it carries on.'), q('dialog .switch')]).toEqual([true, null]);
    const sys = await env.api.system(); vi.spyOn(env.api, 'system').mockResolvedValue({ ...sys, data_dir: 'D:/folo' }); vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const del = vi.spyOn(env.api, 'deleteDataset').mockResolvedValue(); env.open(RemoveDialog, { open: true, dataset: synthDs });
    const box = await until(() => q<HTMLInputElement>('dialog .switch input'), 'delete files switch');
    expect(q('dialog .switch').textContent).toContain('Also delete the 1,000 generated images');
    click(box); click(button('Remove and delete files', q('dialog'))!); await vi.waitFor(() => expect(del).toHaveBeenCalledWith('ds_x', { files: true }));
    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('elsewhere', 'queued', 'ds_other')]); env.open(RemoveDialog, { open: true, dataset: synthDs });
    await until(() => q('dialog')?.textContent?.includes('Its 1,000 generated images can be deleted too once no run is queued or training.'), 'busy note'); expect(q('dialog .switch')).toBeNull();

    env.resetSubcase(); vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const g1 = deferred(), del2 = vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g1.promise), go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(RemoveDialog, { open: true, dataset: userDs }); const dialog = q<HTMLDialogElement>('dialog'), cancelBtn = button('Cancel', q('footer', dialog))!;
    click(button(/Remove/, q('footer', dialog))!); const evCancel = new Event('cancel', { cancelable: true }); dialog.dispatchEvent(evCancel);
    expect([del2.mock.calls.length, cancelBtn.disabled, evCancel.defaultPrevented]).toEqual([1, true, true]);
    env.unmount(); g1.resolve(); await Promise.resolve(); await Promise.resolve(); expect(go).not.toHaveBeenCalled();

    go.mockRestore(); router.go('/datasets/ds_x', { replace: true }); const releaseHold = router.holdWhile((to) => to.path === '/runs'); env.onCleanup(releaseHold);
    const g2 = deferred(); vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g2.promise); env.open(RemoveDialog, { open: true, dataset: userDs });
    click(button(/Remove/, q('dialog footer'))!); router.go('/runs'); expect([router.location.path, router.route.path]).toEqual(['/runs', '/datasets/ds_x']);
    const goSpy = vi.spyOn(router, 'go'); g2.resolve(); await Promise.resolve(); await Promise.resolve(); expect([goSpy.mock.calls.length, router.location.path]).toEqual([0, '/runs']); releaseHold();

    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock'; goSpy.mockClear(); clearToasts(); const g = deferred(); vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g.promise);
      env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_ep' } }); click(button(/Remove/, q('dialog footer'))!);
      interrupt(); g.resolve(); await Promise.resolve(); await Promise.resolve(); expect([goSpy.mock.calls.length, toast.items.length]).toEqual([0, 0]);
    }
    del2.mockClear(); hub.mode = 'connecting'; env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_conn' } });
    const rmBtn = button(/Remove/, q('dialog footer'))!; click(rmBtn); await Promise.resolve(); expect([rmBtn.disabled, del2.mock.calls.length]).toEqual([true, 0]);
  });

  async function setupInspector(opts: { index?: number; classes?: string[]; onnavigate?: (id: string) => void; withStageImg?: boolean } = {}) {
    if (opts.withStageImg) { stubClientSize(800, 600); env.api.imageUrl = () => Promise.resolve('data:image/png;base64,'); }
    const dataset = await env.api.dataset('ds_fasteners'), pager = new ImagePager(dataset.id, undefined, undefined);
    env.onCleanup(() => pager.dispose()); const img = (await pager.at(opts.index ?? 0))!;
    env.open(Inspector, { pager, classes: opts.classes ?? dataset.classes, imageId: img.id, only: null, onnavigate: opts.onnavigate ?? (() => {}), onclose: () => {}, onmissing: () => {} });
    if (opts.withStageImg) { (await until(() => q<HTMLImageElement>('.stage img', env.target), 'stage img')).dispatchEvent(new Event('load')); flushSync(); }
    else await until(() => q('.viewport', env.target), 'inspector viewport');
    return { dataset, pager, img };
  }

  it('handles Inspector legends, hover/selection/box toggle, zoom/pan, rapid J/K stepping, live status, and focus restore', async () => {
    const ds = await env.api.dataset('ds_fasteners'), many = [...ds.classes, ...Array.from({ length: 80 - ds.classes.length }, (_, i) => `extra ${i}`)];
    const { img } = await setupInspector({ classes: many }); await until(() => q('.legend li', env.target), 'legend');
    const here = new Set(img.boxes.map((b) => b.class));
    expect([qa('.legend li', env.target).length, q('.others', env.target)?.textContent]).toEqual([here.size, `${80 - here.size} other classes, none in this image`]);

    const onnavigate = vi.fn(), s2 = await setupInspector({ onnavigate }), labels = () => qa<HTMLButtonElement>('.labels button', env.target);
    await until(() => labels().length >= 2, 'labels'); const [a, b] = labels();
    b!.dispatchEvent(new PointerEvent('pointerenter')); flushSync(); expect([b!.classList.contains('hot'), b!.classList.contains('on'), b!.getAttribute('aria-current')]).toEqual([true, false, null]);
    click(a!); expect([a!.classList.contains('on'), a!.getAttribute('aria-current'), qa('.labels [aria-current]', env.target).length]).toEqual([true, 'true', 1]);
    click(a!); expect(a!.getAttribute('aria-current')).toBeNull();
    b!.dispatchEvent(new PointerEvent('pointerleave')); b!.dispatchEvent(new PointerEvent('pointerenter', { pointerType: 'touch' })); flushSync(); expect(b!.classList.contains('hot')).toBe(false);

    const canvas = q<HTMLElement>('.viewport', env.target);
    expect([canvas.tabIndex, q('.hint', env.target).classList.contains('touched'), q('.split .split-word', env.target)?.textContent]).toEqual([0, false, ' split']);
    pressKey(canvas, 'ArrowRight', { shiftKey: true }); await new Promise((r) => setTimeout(r, 20)); expect(onnavigate).not.toHaveBeenCalled();
    pressKey(canvas, '+'); expect(q('.hint', env.target).classList.contains('touched')).toBe(true);
    pressKey(canvas, 'ArrowRight'); await vi.waitFor(() => expect(onnavigate).toHaveBeenCalled());
    expect(q('dd.path button.copy', env.target)?.getAttribute('aria-label')).toBe(`Copy the path ${s2.img.file}`);

    env.resetSubcase();
    const Original = globalThis.Image, made: HTMLImageElement[] = [];
    globalThis.Image = class extends Original { constructor() { super(); made.push(this); } override get complete() { return false; } } as typeof Image;
    env.onCleanup(() => void (globalThis.Image = Original));
    env.api.imageUrl = (_d, id) => Promise.resolve(`/api/datasets/ds_fasteners/images/${id}`);
    const dataset = await env.api.dataset('ds_fasteners'), pager = new ImagePager(dataset.id, undefined, undefined); env.onCleanup(() => pager.dispose());
    const second = (await pager.at(1))!; await pager.at(2);
    env.open(Inspector, { pager, classes: dataset.classes, imageId: second.id, only: null, onnavigate: () => {}, onclose: () => {}, onmissing: () => {} });
    await until(() => made.filter((im) => im.getAttribute('src')).length >= 2, 'prefetches');
    env.unmount(); expect(made.map((im) => im.getAttribute('src'))).toEqual(made.map(() => ''));

    env.resetSubcase();
    const s3 = await setupInspector({ withStageImg: true }), box = (i: number) => q<HTMLElement>(`.stage .box[data-box="${i}"]`, env.target), lbls = qa<HTMLButtonElement>('.labels button', env.target);
    click(lbls[0]!); expect(box(0).classList.contains('selected')).toBe(true);
    for (let i = 1; i < s3.img.boxes.length; i++) expect(box(i).classList.contains('recede')).toBe(true);
    lbls[0]!.dispatchEvent(new FocusEvent('blur')); lbls[2]!.dispatchEvent(new PointerEvent('pointerenter')); flushSync();
    expect([box(2).classList.contains('active'), box(2).classList.contains('selected'), box(2).classList.contains('recede'), box(0).classList.contains('selected'), box(0).classList.contains('dim'), box(1).classList.contains('recede')]).toEqual([true, false, false, true, false, true]);
    click(lbls[0]!); lbls[0]!.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true })); q('.labels', env.target).dispatchEvent(new PointerEvent('pointerleave')); flushSync();
    expect(qa('.stage .box.selected, .stage .box.recede', env.target)).toHaveLength(0);
    const bBtn = () => q<HTMLButtonElement>('.head-zoom button[aria-keyshortcuts="B"]', env.target); pressKey(q('.viewport', env.target), 'b');
    expect([bBtn().getAttribute('aria-pressed'), qa('.stage .box', env.target).length, q('.viewport', env.target).getAttribute('aria-label')?.includes('(boxes hidden)')]).toEqual(['false', 0, true]);
    click(bBtn()); expect(qa('.stage .box', env.target).length).toBeGreaterThan(0); click(lbls[0]!); click(bBtn()); expect(qa('.stage .box', env.target)).toHaveLength(0);
    click(lbls[0]!); expect([bBtn().getAttribute('aria-pressed'), lbls[0]!.getAttribute('aria-current'), qa('.stage .box', env.target).length > 0]).toEqual(['true', 'true', true]);

    await setupInspector(); await until(() => q('.stage', env.target), 'stage');
    const vp = q<HTMLElement>('.viewport', env.target), zoomBtn = () => q<HTMLButtonElement>('.head-zoom button.zoom', env.target);
    const ptr = (type: string, pointerId: number, x: number, y: number, pointerType = 'mouse') => vp.dispatchEvent(new PointerEvent(type, { pointerId, button: 0, pointerType, clientX: x, clientY: y, bubbles: true }));
    const mouse = (type: string, detail: number, x = 121, y = 81) => vp.dispatchEvent(new MouseEvent(type, { detail, clientX: x, clientY: y, bubbles: true }));
    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 1, 100, 100); ptr('pointermove', 1, 120, 100); ptr('pointerup', 1, 120, 100);
    ptr('pointerdown', 2, 100, 100); ptr('pointerup', 2, 112, 100); ptr('pointerdown', 3, 100, 100, 'touch'); ptr('pointerup', 3, 100, 100, 'touch'); flushSync();
    expect(zoomBtn().textContent).toBe('Fit');
    ptr('pointerdown', 4, 120, 80); ptr('pointerup', 4, 121, 81); mouse('click', 1); flushSync(); const zoomedOnce = zoomBtn().textContent;
    expect([vp.classList.contains('zoomed'), zoomedOnce !== 'Fit']).toEqual([true, true]);
    mouse('click', 2); mouse('dblclick', 2); flushSync(); expect(zoomBtn().textContent).toBe(zoomedOnce);
    mouse('click', 1); mouse('click', 2); mouse('dblclick', 2); flushSync(); expect([zoomBtn().textContent !== zoomedOnce, zoomBtn().textContent !== 'Fit']).toEqual([true, true]);
    pressKey(vp, '0'); expect([zoomBtn().textContent, vp.classList.contains('zoomed')]).toEqual(['Fit', false]);

    env.resetSubcase();
    const ds2 = await env.api.dataset('ds_fasteners'), pager2 = new ImagePager(ds2.id, undefined, undefined); env.onCleanup(() => pager2.dispose());
    const [img0, img1, img2] = await Promise.all([pager2.at(0), pager2.at(1), pager2.at(2)]) as [NonNullable<Awaited<ReturnType<ImagePager['at']>>>, NonNullable<Awaited<ReturnType<ImagePager['at']>>>, NonNullable<Awaited<ReturnType<ImagePager['at']>>>];
    const resolvers = new Map<number, (v: typeof img0) => void>(), atSpy = vi.spyOn(pager2, 'at').mockImplementation((i: number) => new Promise((r) => void resolvers.set(i, r)));
    const imageId = signal<string | null>(img0.id), onnav = vi.fn((nextId: string) => imageId.set(nextId)), onclose = vi.fn();
    env.mount(() => <Inspector pager={pager2} classes={ds2.classes} imageId={imageId.get()} only={null} onnavigate={onnav} onclose={onclose} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'inspector'); const dialog = q<HTMLDialogElement>('dialog', env.target);
    pressKey(dialog, 'j'); pressKey(dialog, 'j'); resolvers.get(2)!(img2); await Promise.resolve(); flushSync(); resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect([onnav.mock.calls.length, onnav.mock.calls.at(-1)?.[0]]).toEqual([1, img2.id]);
    onnav.mockClear(); resolvers.clear(); pressKey(dialog, 'k'); pressKey(dialog, 'j'); resolvers.get(1)!(img1); await Promise.resolve(); flushSync(); expect(onnav).not.toHaveBeenCalled();
    resolvers.clear(); pressKey(dialog, 'k'); dialog.open = false; dialog.dispatchEvent(new Event('close')); flushSync(); resolvers.get(1)!(img1); await Promise.resolve(); flushSync();
    expect([onclose.mock.calls.length, onnav.mock.calls.length]).toEqual([1, 0]);
    dialog.open = true; resolvers.clear(); pressKey(dialog, 'k'); imageId.set(null); flushSync(); resolvers.get(1)!(img1); await Promise.resolve(); flushSync(); expect(onnav).not.toHaveBeenCalled();

    atSpy.mockRestore(); const opener = document.body.appendChild(document.createElement('button')); env.onCleanup(() => opener.remove()); opener.focus();
    const liveId = signal<string | null>(img0.id);
    env.mount(() => <Inspector pager={pager2} classes={ds2.classes} imageId={liveId.get()} only={null} onnavigate={(n) => liveId.set(n)} onclose={() => liveId.set(null)} onmissing={() => {}} />);
    await until(() => q('.viewport', env.target), 'live inspector');
    const dlg = q<HTMLDialogElement>('dialog', env.target), status = () => q('[data-inspector-status]', env.target);
    expect([status().getAttribute('role'), status().getAttribute('aria-live'), status().textContent?.trim()]).toEqual(['status', 'polite', '']);
    pressKey(dlg, 'b'); expect(status().textContent).toBe('Boxes hidden.');
    pressKey(dlg, 'j'); await until(() => liveId.peek() === img1.id && status().textContent?.includes('image 2 of'), 'stepped announcement');
    expect(status().textContent).toContain('boxes hidden'); dlg.open = false; dlg.dispatchEvent(new Event('close')); flushSync(); expect(document.activeElement).toBe(opener);
  });
});

describe('ImageGrid visible-over-overscan thumbnail priority & async open cancellation', () => {
  it('runs one frame request per scroll step, drops cancelled callbacks, and keeps later work out of a running frame', () => {
    let id = 0; const frames = new Map<number, FrameRequestCallback>(), ran: string[] = [], cancelled: number[] = [];
    const frame = () => { const now = [...frames.values()]; frames.clear(); for (const f of now) f(0); };
    vi.stubGlobal('requestAnimationFrame', (f: FrameRequestCallback) => (frames.set(++id, f), id)); vi.stubGlobal('cancelAnimationFrame', (n: number) => { cancelled.push(n); frames.delete(n); });
    try {
      const next = frameBatch(), add = (seq: number, name: string) => next(seq, () => void ran.push(name));
      const offA = add(1, 'a'); add(1, 'b'); const offC = add(1, 'c'); offA(); expect(frames.size).toBe(1);
      frame(); expect([ran, frames.size]).toEqual([['b', 'c'], 0]); offC(); expect(cancelled).toEqual([]);
      const offD = add(1, 'd'); offD(); offD(); expect(frames.size).toBe(0);
      add(1, 'e'); expect(frames.size).toBe(1); const offF = add(2, 'f'); add(2, 'g'); expect([...frames.keys()]).toEqual([id - 1, id]); offF();
      ran.length = 0; frame(); expect(ran).toEqual(['e', 'g']);
      ran.length = 0; next(2, () => { ran.push('h'); add(2, 'i'); }); frame(); expect([ran, frames.size]).toEqual([['h'], 1]); frame(); expect(ran).toEqual(['h', 'i']);
      ran.length = cancelled.length = 0; const offJ = next(2, () => { ran.push('j'); offJ(); }); frame(); expect([ran, cancelled]).toEqual([['j'], []]);
      next(2, () => { throw new Error('tile'); }); expect(frame).toThrow('tile'); add(2, 'k'); frame(); expect(ran).toEqual(['j', 'k']);
    } finally { vi.unstubAllGlobals(); }
  });

  const saved = hub.api; let gridTop = 0;
  beforeEach(() => {
    vi.useFakeTimers(); gridTop = 0;
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) { return this.classList.contains('grid') ? 800 : 0; });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) { const top = this.classList.contains('grid') ? gridTop : 0; return { top, bottom: top, left: 0, right: 0, width: 800, height: 0, x: 0, y: top, toJSON: () => ({}) } as DOMRect; });
    vi.spyOn(window, 'innerHeight', 'get').mockReturnValue(460);
  });
  afterEach(() => { hub.api = saved; vi.restoreAllMocks(); vi.useRealTimers(); document.body.innerHTML = ''; });
  const idxOf = (id: string) => Number(id.replace('img_', ''));
  const scrollToRow = async (row: number, ms = 16) => { gridTop = -row * 154; window.dispatchEvent(new Event('scroll')); await vi.advanceTimersByTimeAsync(ms); flushSync(); };

  it('prioritizes visible thumbnails over overscan, sets fetchpriority, avoids deep reloads, and drops stale async opens', async () => {
    const requested: string[] = [], pageLoads: number[] = [], gate = deferred(); let gateOff = -1;
    hub.api = makePagedApi({ total: 400, onRead: async (qOpts) => { pageLoads.push(qOpts.offset ?? 0); if ((qOpts.offset ?? 0) === gateOff) await gate.promise; }, onImageUrl: (id) => void requested.push(id) });
    const pager = new ImagePager('ds_1', undefined, undefined); await pager.at(0); await pager.at(100);
    const { container, unmount } = render(() => <ImageGrid pager={pager} classes={['car']} density="m" boxes={false} only={null} onopen={() => {}} />);
    try {
      flushSync(); await vi.advanceTimersByTimeAsync(40); flushSync(); requested.length = 0;
      const frames = vi.spyOn(globalThis, 'requestAnimationFrame');
      try { await scrollToRow(10); expect(frames.mock.calls.length).toBeLessThan(6); } finally { frames.mockRestore(); } // One per tile makes 17.
      const immediate = [...requested];
      expect([immediate.length > 0, immediate.every((id) => idxOf(id) >= 40 && idxOf(id) < 52)]).toEqual([true, true]);
      await vi.advanceTimersByTimeAsync(20); flushSync();
      expect([requested.length > immediate.length, requested.some((id) => idxOf(id) < 40), requested.some((id) => idxOf(id) >= 52)]).toEqual([true, true, true]);

      requested.length = 0; gateOff = 200; await scrollToRow(55, 64); expect(requested).toEqual([]);
      gate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync();
      expect([requested.length > 0, requested.every((id) => idxOf(id) >= 220 && idxOf(id) < 232)]).toEqual([true, true]);
      await vi.advanceTimersByTimeAsync(20); flushSync(); expect(requested.some((id) => idxOf(id) < 220)).toBe(true);

      requested.length = 0; gateOff = -1;
      const allowed = new Set([20, 26, 32].flatMap((r) => Array.from({ length: 12 }, (_, k) => r * 4 + k)));
      for (const row of [20, 26, 32]) await scrollToRow(row);
      expect([requested.length > 0, requested.every((id) => allowed.has(idxOf(id))), requested.some((id) => idxOf(id) >= 140)]).toEqual([true, true, false]);
      await vi.advanceTimersByTimeAsync(0); flushSync(); expect(container.querySelector<HTMLImageElement>('[data-i="128"] img')?.getAttribute('fetchpriority')).toBe('high');
      await vi.advanceTimersByTimeAsync(20); flushSync(); await vi.advanceTimersByTimeAsync(0); flushSync();
      expect(container.querySelector<HTMLImageElement>('[data-i="140"] img')?.getAttribute('fetchpriority')).toBe('low');
      pageLoads.length = 0; pager.reload(); flushSync(); await vi.advanceTimersByTimeAsync(0); expect(pageLoads).not.toContain(0);
    } finally { unmount(); }

    let openGate = deferred();
    hub.api = makePagedApi({ total: 400, onRead: async (qOpts) => { if ((qOpts.offset ?? 0) === 100) await openGate.promise; } });
    const opened: Array<[number, string]> = [];
    const openGrid = async (dsId: string) => { const p = new ImagePager(dsId, undefined, undefined); await p.at(0); const v = render(() => <ImageGrid pager={p} classes={['car']} density="m" boxes={false} only={null} onopen={(i, id) => opened.push([i, id])} />); flushSync(); return v; };
    gridTop = -24 * 154; const v1 = await openGrid('ds_1'); v1.container.querySelector<HTMLElement>('[data-i="100"]')!.click();
    v1.unmount(); openGate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync(); expect(opened).toEqual([]);
    openGate = deferred(); const v2 = await openGrid('ds_2');
    try { v2.container.querySelector<HTMLElement>('[data-i="100"]')!.click(); v2.container.querySelector<HTMLElement>('[data-i="99"]')!.click(); openGate.resolve(); await vi.advanceTimersByTimeAsync(0); flushSync(); expect(opened).toEqual([[99, 'img_99']]); } finally { v2.unmount(); }
  });
});
