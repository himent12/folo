// @vitest-environment happy-dom
// Component tests for Dataset toolbar controls, RemoveDialog, DatasetInsights + CLI curation, IssueList, and StatsTab.
import { flush as flushSync, signal, tick } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Run, Split } from '$lib/api/types';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { RemoveDialog } from './DatasetCurateCli';
import StatsTab, { DatasetInsights, IssueList } from './StatsTab';
import { button, captureDownloads, clearToasts, click, deferred, makeDataset, makeStats, pressKey, q, qa, radio, stubClipboard, until, useDatasetDom } from './testHelpers';
import { ClassFilterStrip, ClassPicker, DisplayMenu } from './ToolbarControls';

const DS = makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'nut', 'washer', 'rivet'], splits: { train: 800, val: 160, test: 40 } });
const CLEAN_ST = makeStats({ boxes: 1600, class_counts: [420, 410, 390, 380], box_size_hist: { edges: [0, 0.05, 1], counts: [20, 1580] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 400, 600] } });
const mockRun = (name: string, status: Run['status'], dataset_id: string) => ({ name, status, config: { dataset_id } }) as Run;

describe('Dataset toolbar controls (ClassFilterStrip, ClassPicker, DisplayMenu)', () => {
  const env = useDatasetDom();

  it('toggles class chips, expands overflow, handles ClassPicker type-ahead/Escape/focus, and closes DisplayMenu on Escape', async () => {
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

    // ClassPicker: counts, type-ahead with IME safety, ArrowDown/Escape/focusout/unmount safety.
    env.resetSubcase();
    const trigger = () => q<HTMLButtonElement>('button[aria-haspopup="listbox"]', env.target);
    env.open(ClassPicker, { classes: ['circle', 'square'], counts: [1441, 1], value: undefined, onchange: () => {} });
    click(trigger());
    expect(qa('[role="option"]', env.target).map((o) => o.querySelector('.n')!.textContent!.trim())).toEqual(['boxes', '1,441 boxes', '1 box']);

    env.open(ClassPicker, { classes: ['person', 'tie', 'tennis racket', 'toaster', 'toothbrush', 'teddy bear'], value: undefined, onchange: () => {} });
    click(trigger());
    const list = () => q<HTMLElement>('[role="listbox"]', env.target);
    const focused = () => document.activeElement?.querySelector('.name')?.textContent;
    vi.useFakeTimers({ toFake: ['Date'] });
    env.onCleanup(() => void vi.useRealTimers());
    pressKey(list(), 't'); expect(focused()).toBe('tie');
    pressKey(list(), 'o'); pressKey(list(), 'o'); expect(focused()).toBe('toothbrush');
    for (const want of ['teddy bear', 'tie', 'tennis racket']) { vi.advanceTimersByTime(1500); pressKey(list(), 't'); expect(focused()).toBe(want); }
    vi.advanceTimersByTime(1500);
    const composing = pressKey(list(), 'p', { isComposing: true });
    expect([composing.defaultPrevented, focused()]).toEqual([false, 'tennis racket']);
    pressKey(list(), 't'); pressKey(list(), 'Escape'); click(trigger()); pressKey(list(), 'p');
    expect(focused()).toBe('person');

    env.resetSubcase();
    const outside = document.body.appendChild(document.createElement('button'));
    env.onCleanup(() => outside.remove());
    env.open(ClassPicker, { classes: ['circle', 'square'], value: undefined, onchange: () => {} });
    const winEsc = vi.fn();
    const onWin = (e: KeyboardEvent) => e.key === 'Escape' && winEsc(e);
    window.addEventListener('keydown', onWin);
    env.onCleanup(() => window.removeEventListener('keydown', onWin));
    trigger().focus(); pressKey(trigger(), 'ArrowDown'); await tick();
    expect(q('[role="listbox"]', env.target)).not.toBeNull();
    trigger().focus(); pressKey(trigger(), 'ArrowDown');
    expect(document.activeElement?.getAttribute('role')).toBe('option');
    trigger().focus(); pressKey(trigger(), 'Escape');
    expect([q('[role="listbox"]', env.target), winEsc.mock.calls.length]).toEqual([null, 0]);
    expect(document.activeElement).toBe(trigger());
    click(trigger()); await tick();
    q('.picker', env.target).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: outside })); flushSync();
    expect(q('[role="listbox"]', env.target)).toBeNull();
    outside.focus(); click(trigger()); env.unmount(); outside.focus(); await tick();
    expect(document.activeElement).toBe(outside);

    // DisplayMenu Escape from popover and trigger
    env.resetSubcase();
    const dmEsc = vi.fn();
    const onDmWin = (e: KeyboardEvent) => e.key === 'Escape' && dmEsc();
    window.addEventListener('keydown', onDmWin);
    env.onCleanup(() => window.removeEventListener('keydown', onDmWin));
    env.open(DisplayMenu, { boxes: true, density: 'm', onboxes: () => {}, ondensity: () => {} });
    const dmTrigger = q<HTMLButtonElement>('button.trigger', env.target);
    for (const fromTrigger of [false, true]) {
      click(dmTrigger); await tick();
      expect(dmTrigger.getAttribute('aria-expanded')).toBe('true');
      const pop = q('.pop', env.target); expect(pop).not.toBeNull();
      if (fromTrigger) dmTrigger.focus();
      pressKey(fromTrigger ? dmTrigger : pop, 'Escape');
      expect([dmTrigger.getAttribute('aria-expanded'), dmEsc.mock.calls.length]).toEqual(['false', 0]);
      expect(document.activeElement).toBe(dmTrigger);
    }
  });
});

describe('DatasetInsights, CLI curation, IssueList, and StatsTab', () => {
  const env = useDatasetDom();

  it('renders DatasetInsights alerts/jumps/splits and toggles/copies CLI curation commands', async () => {
    const activeClass = signal<number | undefined>(undefined), activeSplit = signal<'all' | Split>('all');
    const onSelectClass = vi.fn((c: number | undefined) => activeClass.set(c));
    const onSelectSplit = vi.fn((s: 'all' | Split) => activeSplit.set(s));
    const onOpenStats = vi.fn();
    const root = () => q('[data-dataset-insights]', env.target);

    env.mount(() => (
      <DatasetInsights
        dataset={DS} activeClass={activeClass.get()} activeSplit={activeSplit.get()}
        stats={makeStats({ boxes: 1450, empty_images: 140, broken_labels: 2, class_counts: [900, 400, 110, 40], box_size_hist: { edges: [0, 0.05, 1], counts: [220, 1230] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } })}
        counts={{ error: 2, warning: 5, info: 140, by_kind: {} }}
        onSelectClass={onSelectClass} onSelectSplit={onSelectSplit} onOpenStats={onOpenStats}
      />
    ));
    for (const s of ['22.5× class imbalance', 'bolt', 'rivet', '2 broken', '140 empty (14%)', '15% tiny', '5 warnings']) expect(root().textContent).toContain(s);
    const jumpBtn = q<HTMLButtonElement>('[data-inspect-rarest]', env.target);
    expect(jumpBtn.textContent).toContain('Inspect rarest: rivet');
    click(jumpBtn); expect([onSelectClass.mock.calls.at(-1)?.[0], jumpBtn.getAttribute('aria-pressed')]).toEqual([3, 'true']);
    click(jumpBtn); expect(onSelectClass).toHaveBeenLastCalledWith(undefined);
    const valPill = qa<HTMLButtonElement>('.spill', env.target).find((b) => b.textContent?.includes('val'))!;
    click(valPill); expect(onSelectSplit).toHaveBeenLastCalledWith('val');
    click(valPill); expect(onSelectSplit).toHaveBeenLastCalledWith('all');
    click(q<HTMLButtonElement>('.stats-link', env.target)); expect(onOpenStats).toHaveBeenCalledTimes(1);

    const baseProps = { activeClass: undefined, activeSplit: 'all' as const, onSelectClass: () => {}, onSelectSplit: () => {}, onOpenStats: () => {} };
    env.open(DatasetInsights, { dataset: DS, stats: CLEAN_ST, ...baseProps });
    expect([root().textContent?.includes('1.1× balanced'), root().textContent?.includes('Labels clean'), q('[data-empty-indicator]', env.target)]).toEqual([true, true, null]);
    env.open(DatasetInsights, {
      dataset: { ...DS, splits: { train: 5000, val: 0, test: 0 } },
      stats: makeStats({ boxes: 10000, empty_images: 1, broken_labels: 3, class_counts: [2500, 2500, 2500, 2500], box_size_hist: { edges: [0, 0.05, 1], counts: [0, 10000] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [1, 0, 4999] } }),
      counts: { error: 5, warning: 0, info: 1, by_kind: { broken_label: 3, corrupt_image: 1, missing_image: 1 } }, ...baseProps,
    });
    for (const s of ['3 broken', '2 unreadable', '1 empty (<1%)', 'no val']) expect(root().textContent).toContain(s);
    env.open(DatasetInsights, { dataset: { ...DS, splits: { train: 0, val: 0, test: 0 } }, stats: makeStats({ boxes: 0, class_counts: [0, 0, 0, 0], box_size_hist: { edges: [0, 1], counts: [0] }, boxes_per_image_hist: { edges: [0, 1], counts: [0] } }), ...baseProps });
    expect(q('.split-bar', env.target)).toBeNull();
    env.open(DatasetInsights, { dataset: DS, stats: CLEAN_ST, counts: { error: 0, warning: 6, info: 0, by_kind: { duplicate_image: 3, duplicate_label: 1, clipped_box: 2 } }, ...baseProps });
    expect([q('[data-duplicate-images]', root()).textContent, q('[data-duplicate-labels]', root()).textContent, root().textContent]).toEqual([
      expect.stringContaining('3 duplicate images'), expect.stringContaining('1 duplicate label'), expect.stringContaining('2 other warnings'),
    ]);

    // CLI curation drawer inside DatasetInsights
    env.resetSubcase();
    const curDs = signal(makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: 'D:/datasets/fasteners', classes: ['bolt', 'hex nut', '-washer'], splits: { train: 800, val: 160, test: 40 } }));
    const curSt = makeStats({ boxes: 1450, empty_images: 140, class_counts: [900, 400, 150], box_size_hist: { edges: [0, 0.05, 1], counts: [50, 1400] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } });
    const curCls = signal<number | undefined>(undefined);
    env.mount(() => <DatasetInsights dataset={curDs.get()} stats={curSt} activeClass={curCls.get()} activeSplit="all" onSelectClass={() => {}} onSelectSplit={() => {}} onOpenStats={() => {}} />);
    const toggle = q<HTMLButtonElement>('[data-curate-toggle]', env.target);
    expect([toggle.getAttribute('aria-expanded'), q('[data-dataset-curate-cli]', env.target)]).toEqual(['false', null]);
    click(toggle);
    const cliLine = () => q('[data-dataset-curate-cli] pre.line', env.target)?.textContent;
    expect(cliLine()).toBe('folo dataset check D:/datasets/fasteners --perceptual --fix-dry-run');
    click(radio('Filter', q('[data-dataset-curate-cli]', env.target))!);
    curCls.set(1); flushSync();
    const expectedFilter = "folo dataset filter D:/datasets/fasteners --out <out_dir>/fasteners-filtered --include-class 'hex nut' --drop-empty-images";
    expect(cliLine()).toBe(expectedFilter);
    const write = stubClipboard(env);
    click(q<HTMLButtonElement>('[data-dataset-curate-cli] button[aria-label="Copy command"]', env.target));
    await Promise.resolve();
    expect(write).toHaveBeenCalledWith(expectedFilter);
    expect(toast.items.at(-1)?.detail).toBe('Replace <out_dir> before running this filter command.');
    click(radio('Export COCO', q('[data-dataset-curate-cli]', env.target))!);
    const exportOpts = q('[data-coco-export-options]', env.target);
    click(radio('Reference', exportOpts)!);
    click(q<HTMLButtonElement>('[role="switch"]', exportOpts));
    expect(cliLine()).toBe('folo dataset export D:/datasets/fasteners --out <out_dir> --format coco --images reference --pretty');
    curDs.set({ ...curDs.peek(), id: 'ds_other', name: 'other', splits: { train: 50, val: 0, test: 0 } }); flushSync();
    expect(q('[data-dataset-curate-cli]', env.target)).toBeNull();
  });

  it('lists and filters issues in IssueList and renders StatsTab health, KPIs, class balance, exports, and CLI', async () => {
    const rows = () => qa('li', env.target);
    const radios = () => qa<HTMLButtonElement>('[role="radio"]', env.target);
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' });
    await until(() => rows().length === 3, 'three errors');
    for (const li of rows()) expect(li.querySelector('.fix')?.textContent).toMatch(/delete line \d+$/);
    const sevCounts = await until(() => (radios()[0]?.querySelector('.meta') ? radios().map((b) => b.textContent?.replace(/\s+/g, '')) : null), 'counts');
    expect([sevCounts[0], sevCounts[1]]).toEqual(['Errors3', 'Warnings3']);
    expect(qa('select option', env.target).map((o) => o.textContent).slice(1)).toEqual(['Broken label · 1', 'Class out of range · 1', 'Box out of range · 1']);

    const read = vi.spyOn(env.api, 'datasetIssues');
    click(radios()[1]!);
    await until(() => rows().length === 3 && rows().every((li) => /clip|remove this copy/.test(li.querySelector('.fix')?.textContent ?? '')), 'warnings');
    expect(read.mock.calls[0]?.[1]).toEqual({ severity: 'warning', offset: 0, limit: 1000 });
    click(radios()[2]!);
    await until(() => rows().length > 0 && rows()[0]?.querySelector('.msg')?.textContent === 'no boxes (a background image)', 'notes');
    expect(q('.fix', env.target)).toBeNull();

    read.mockRestore();
    const real = env.api.datasetIssues.bind(env.api);
    const legacy = vi.spyOn(env.api, 'datasetIssues').mockImplementation(async (id, qObj) => {
      const { counts: _, ...older } = await real(id, qObj);
      return qObj.severity && !qObj.kind ? (({ counts: _c, ...o }) => o)(await real(id, {})) : older;
    });
    env.open(IssueList, { datasetId: 'ds_shapes_hard', path: 'D:/data/shapes-hard', severity: 'error' });
    await until(() => rows().length === 3, 'legacy errors');
    expect([legacy.mock.calls.some(([, qObj]) => qObj.kind === 'broken_label'), radios()[0]?.querySelector('.meta')]).toEqual([true, null]);
    for (const [path, want] of [["D:/O'Brien/data", "folo dataset check 'D:/O''Brien/data' --fix-dry-run --json"], ['D:/My Datasets/$shapes', "folo dataset check 'D:/My Datasets/$shapes' --fix-dry-run --json"]] as const) {
      env.open(IssueList, { datasetId: 'ds_shapes_hard', path, severity: 'error' });
      expect(q('pre code', env.target)?.textContent).toBe(want);
    }

    // StatsTab
    env.resetSubcase();
    const dataset = await env.api.dataset('ds_shapes_hard');
    const counts = (await env.api.datasetIssues('ds_shapes_hard', { limit: 1 })).counts;
    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, onclass: () => {} });
    const shows = qa<HTMLButtonElement>('button.haction', env.target);
    expect(shows).toHaveLength(3);
    click(shows[1]!);
    const ev = q(`#${shows[1]!.getAttribute('aria-controls')}`, env.target);
    expect([shows[1]!.getAttribute('aria-expanded'), ev?.matches('li.evidence'), ev?.querySelector('[role="radio"]')]).toEqual(['true', true, null]);
    click(shows[0]!);
    expect([qa('.evidence', env.target).length, shows[1]!.getAttribute('aria-expanded')]).toEqual([1, 'false']);
    await tick();
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Boxes per image', 'Classes']);
    env.open(StatsTab, { dataset, stats: { ...dataset.stats!, broken_labels: 0, empty_images: 0 }, onclass: () => {} });
    expect(qa('.kpis .k-label', env.target).map((e) => e.textContent)).toEqual(['Images', 'Boxes', 'Empty images', 'Broken labels']);
    const clean = { ...dataset.stats!, broken_labels: 0, empty_images: 0, class_counts: dataset.stats!.class_counts.map(() => 1000), box_size_hist: { edges: [0, 0.05, 1], counts: [0, 6000] } };
    env.open(StatsTab, { dataset, stats: clean, onclass: () => {} });
    expect([q('#ds-health', env.target), !!q('.kpis', env.target)]).toEqual([null, true]);

    let cleared = 0;
    const dl = captureDownloads(env);
    env.open(StatsTab, { dataset, stats: dataset.stats!, counts, activeClass: 1, activeSplit: 'val', onclass: () => {}, onclearclass: () => void cleared++ });
    const details = q<HTMLDetailsElement>('#ds-health details', env.target);
    details.open = true; details.dispatchEvent(new Event('toggle')); flushSync();
    expect([q('#ds-health summary .h-count', env.target)?.textContent, qa('#ds-health summary .h-sev', env.target).length]).toEqual([`${qa('.hitems > li', env.target).length} findings`, 0]);
    const activeBars = qa<HTMLButtonElement>('#ds-balance .bars button[aria-current="true"]', env.target);
    expect(activeBars).toHaveLength(1);
    expect(activeBars[0]!.querySelector('.cname')?.textContent).toBe(dataset.classes[1]);
    click(q<HTMLButtonElement>('#ds-balance button.clear-cls', env.target));
    expect(cleared).toBe(1);
    click(q<HTMLButtonElement>('[data-dataset-report-export="csv"]', env.target));
    click(q<HTMLButtonElement>('[data-dataset-report-export="json"]', env.target));
    expect([dl.clickSpy.mock.calls.length, dl.raw.length]).toEqual([2, 2]);
    click(q<HTMLButtonElement>('[data-stats-curate-toggle]', env.target));
    click(radio('Convert', q('[data-dataset-curate-cli]', env.target))!);
    expect(q('[data-dataset-curate-cli] pre.line', env.target)?.textContent).toContain('folo dataset convert');
  });
});

describe('RemoveDialog', () => {
  const env = useDatasetDom();
  const synthDs = { id: 'ds_x', name: 'shapes-synth', path: 'D:/folo/datasets/shapes-synth', splits: { train: 800, val: 200, test: 0 } };
  const userDs = { id: 'ds_x', name: 'cells', path: 'D:/data/cells' };

  it('shows run impact, gates file deletion, locks in-flight cancel, and guards navigation/epoch/connecting', async () => {
    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('a', 'completed', 'ds_x'), mockRun('b', 'running', 'ds_x'), mockRun('c', 'completed', 'ds_other')]);
    env.open(RemoveDialog, { open: true, dataset: userDs });
    await until(() => q('dialog')?.textContent?.includes('2 runs trained on it.'), 'run impact');
    expect([q('dialog').textContent?.includes('b is training or queued on it now: it carries on.'), q('dialog .switch')]).toEqual([true, null]);

    const sys = await env.api.system();
    vi.spyOn(env.api, 'system').mockResolvedValue({ ...sys, data_dir: 'D:/folo' });
    vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const del = vi.spyOn(env.api, 'deleteDataset').mockResolvedValue();
    env.open(RemoveDialog, { open: true, dataset: synthDs });
    const box = await until(() => q<HTMLInputElement>('dialog .switch input'), 'delete files switch');
    expect(q('dialog .switch').textContent).toContain('Also delete the 1,000 generated images');
    click(box); click(button('Remove and delete files', q('dialog'))!);
    await vi.waitFor(() => expect(del).toHaveBeenCalledWith('ds_x', { files: true }));

    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('elsewhere', 'queued', 'ds_other')]);
    env.open(RemoveDialog, { open: true, dataset: synthDs });
    await until(() => q('dialog')?.textContent?.includes('Its 1,000 generated images can be deleted too once no run is queued or training.'), 'busy note');
    expect(q('dialog .switch')).toBeNull();

    env.resetSubcase();
    vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const g1 = deferred();
    const del2 = vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g1.promise);
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(RemoveDialog, { open: true, dataset: userDs });
    const dialog = q<HTMLDialogElement>('dialog');
    const cancelBtn = button('Cancel', q('footer', dialog))!;
    click(button(/Remove/, q('footer', dialog))!);
    expect([del2.mock.calls.length, cancelBtn.disabled]).toEqual([1, true]);
    const ev = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);
    env.unmount(); g1.resolve(); await Promise.resolve(); await Promise.resolve();
    expect(go).not.toHaveBeenCalled();

    go.mockRestore();
    router.go('/datasets/ds_x', { replace: true });
    const releaseHold = router.holdWhile((to) => to.path === '/runs');
    env.onCleanup(releaseHold);
    const g2 = deferred();
    vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g2.promise);
    env.open(RemoveDialog, { open: true, dataset: userDs });
    click(button(/Remove/, q('dialog footer'))!);
    router.go('/runs');
    expect([router.location.path, router.route.path]).toEqual(['/runs', '/datasets/ds_x']);
    const goSpy = vi.spyOn(router, 'go');
    g2.resolve(); await Promise.resolve(); await Promise.resolve();
    expect([goSpy.mock.calls.length, router.location.path]).toEqual([0, '/runs']);
    releaseHold();

    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock'; goSpy.mockClear(); clearToasts();
      const g = deferred();
      vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g.promise);
      env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_ep' } });
      click(button(/Remove/, q('dialog footer'))!);
      interrupt(); g.resolve(); await Promise.resolve(); await Promise.resolve();
      expect([goSpy.mock.calls.length, toast.items.length]).toEqual([0, 0]);
    }
    del2.mockClear(); hub.mode = 'connecting';
    env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_conn' } });
    const btn = button(/Remove/, q('dialog footer'))!;
    expect(btn.disabled).toBe(true);
    click(btn); await Promise.resolve();
    expect(del2).not.toHaveBeenCalled();
  });
});
