// @vitest-environment happy-dom
// Tests for video active-learning provenance UI: helpers, ProvenanceBadge/ProvenancePanel, gallery filters, editor model-proposal & empty-frame review, and leakage-safe DatasetDialog live preview.
import { deep, flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, hub } from '$lib/api/index';
import type { Dataset, LabelDatasetRequest, LabelImage, LabelImageProvenance, LabelJob, LabelSplitSummary } from '$lib/api/types';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { encodeRgbaToBmp24 } from '$lib/video/scanner';
import { DatasetDialog, type DatasetDialogProps } from './Dialogs';
import { LabelTile } from './ImagesArea';
import { formatTimestampMs, hasVideoProvenance, ProvenanceBadge, ProvenancePanel, reasonLabel, splitHintLabel } from './Provenance';
import {
  addBox, button, byAria, click, deferred, editor, footer, inEditor, loadEditorImage, makeLabelImage,
  openEditor, openJobPage, pressKey, q, qa, settle, submitForm, typeInput, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom(), noop = () => {};
const text = (root: ParentNode = document.body) => root.textContent ?? '';
const selectByAria = (label: string, root: ParentNode = document) => root.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`);
const setSelect = (el: HTMLSelectElement, value: string) => { el.value = value; el.dispatchEvent(new Event('change', { bubbles: true })); flushSync(); };

const makeProv = (over: Partial<LabelImageProvenance> = {}): LabelImageProvenance => ({
  clip: 'dashcam-01.mp4', timestamp_ms: 65_400, frame_index: 1962, model_id: 'm_fasteners_s', model_name: 'folo-s',
  reasons: ['uncertain'], detail: 'Low-confidence car box (0.31) near occlusion.', score: 0.87, proposed_boxes: 2, split_hint: 'train', ...over,
});

function makeVideoJobFixture(reviewed = false): { job: LabelJob; images: LabelImage[] } {
  const frame = (id: string, file: string, boxes: LabelImage['boxes'], metadata: Partial<LabelImageProvenance>) =>
    makeLabelImage({ id, file, status: 'labeled', source: 'model', reviewed, boxes, provenance: makeProv({ proposed_boxes: boxes.length, ...metadata }) });
  const images = [
    frame('v1', 'dashcam-01_00010.jpg', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 100 }], {
      timestamp_ms: 10_000, frame_index: 300, reasons: ['uncertain', 'disagreement'], compare_model_id: 'm_baseline_n', compare_model_name: 'folo-n',
      detail: 'Primary and comparison models disagree on bolt box.', score: 0.94,
    }),
    frame('v2', 'dashcam-01_00045.jpg', [], { timestamp_ms: 45_500, frame_index: 1365, reasons: ['empty_frame', 'disappeared'], detail: 'Tracked object disappeared for 3 frames.', score: 0.82 }),
    frame('v3', 'dashcam-02_00020.jpg', [{ class: 1, x1: 40, y1: 30, x2: 140, y2: 110 }], { clip: 'dashcam-02.mp4', timestamp_ms: 20_000, frame_index: 600, split_hint: 'val', detail: 'Borderline nut confidence 0.34.', score: 0.71 }),
    frame('v4', 'holdout-03_00015.jpg', [{ class: 0, x1: 60, y1: 50, x2: 160, y2: 130 }], { clip: 'holdout-03.mp4', timestamp_ms: 15_200, frame_index: 456, split_hint: 'test', reasons: ['representative_holdout'], detail: 'Uniformly sampled representative holdout frame.', score: 0.5 }),
  ];
  const job: LabelJob = {
    id: 'lb_video_1', name: 'dashcam-active', classes: ['bolt', 'nut'], instructions: 'Check hard video frames.',
    created: new Date().toISOString(), status: 'idle',
    counts: { images: images.length, pending: 0, labeled: images.length, failed: 0, boxes: images.reduce((n, i) => n + i.boxes.length, 0) },
    run: null, usage: { calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null }, dataset_id: null,
  };
  return { job, images };
}

function wireVideoJob(fixture: { job: LabelJob; images: LabelImage[] }) {
  const store = fixture.images.map((i) => ({ ...i, boxes: i.boxes.map((b) => ({ ...b })) }));
  vi.spyOn(env.api, 'labelJob').mockImplementation(async () => ({
    ...fixture.job,
    counts: {
      images: store.length, pending: store.filter((i) => i.status === 'pending').length,
      labeled: store.filter((i) => i.status === 'labeled').length, failed: store.filter((i) => i.status === 'failed').length,
      boxes: store.reduce((n, i) => n + i.boxes.length, 0),
    },
  }));
  vi.spyOn(env.api, 'labelImages').mockImplementation(async (_id, qOpts) => {
    const filtered = qOpts?.ids ? store.filter((i) => qOpts.ids!.includes(i.id)) : store;
    return { total: filtered.length, images: filtered.map((i) => ({ ...i })) };
  });
  vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
  vi.spyOn(env.api, 'labelLogs').mockResolvedValue({ lines: [] });
  const reviewSpy = vi.spyOn(env.api, 'reviewLabelImage').mockImplementation(async (_jobId, imageId, reviewed) => {
    const found = store.find((i) => i.id === imageId)!; found.reviewed = reviewed; return { ...found };
  });
  const updateSpy = vi.spyOn(env.api, 'updateLabelImage').mockImplementation(async (_jobId, imageId, boxes) => {
    const found = store.find((i) => i.id === imageId)!; found.boxes = boxes; found.status = 'labeled'; found.source = 'manual'; found.reviewed = true; return { ...found };
  });
  return { store, reviewSpy, updateSpy };
}

describe('Provenance helpers, badge, and inspector panel', () => {
  it('formats timestamps, selection reasons, split hints, and detects video provenance', () => {
    expect([0, -50, Number.NaN, 1_240, 59_960, 65_400, 3_661_500].map(formatTimestampMs))
      .toEqual(['00:00.0', '00:00.0', '00:00.0', '00:01.2', '01:00.0', '01:05.4', '01:01:01.5']);
    expect(['uncertain', 'disappeared', 'disagreement', 'empty_frame', 'representative_holdout', 'motion_blur', 'low-iou_spike', '   '].map(reasonLabel))
      .toEqual(['Uncertain', 'Disappeared', 'Disagreement', 'Empty frame', 'Untouched test', 'Motion blur', 'Low iou spike', 'Selected']);
    expect([splitHintLabel('train'), splitHintLabel('val'), splitHintLabel('test'), hasVideoProvenance([]), hasVideoProvenance([makeLabelImage()]), hasVideoProvenance([makeLabelImage(), makeLabelImage({ provenance: makeProv() })])])
      .toEqual(['Train', 'Val', 'Untouched test', false, false, true]);
  });

  it('renders ProvenanceBadge and ProvenancePanel with full metadata and proposal delta', () => {
    const prov = makeProv({
      clip: 'yard-cam-04.mp4', timestamp_ms: 125_300, frame_index: 3759, model_id: 'm_yard_s', model_name: 'yard-folo-s',
      compare_model_id: 'm_yard_n', compare_model_name: 'yard-folo-n', reasons: ['uncertain', 'disagreement', 'custom_glare'],
      detail: 'Disagreement at IoU 0.18 with glare on windshield.', score: 0.92, proposed_boxes: 3, split_hint: 'test',
    });
    const common = ['yard-cam-04.mp4', '02:05.3', 'Untouched test', 'Uncertain', 'Disagreement'];

    env.mount(() => <ProvenanceBadge provenance={prov} density="m" />);
    const badge = q('[data-provenance-badge]', env.target);
    for (const item of [...common, '+1']) expect(badge.textContent, `badge: ${item}`).toContain(item);

    env.mount(() => <ProvenanceBadge provenance={makeProv({ reasons: ['representative_holdout'], split_hint: 'test' })} density="m" />);
    expect(qa('.pchip', env.target).map((c) => c.textContent?.trim())).toEqual(['Untouched test']);

    env.mount(() => <ProvenancePanel provenance={prov} boxCount={2} />);
    const panel = q('[data-provenance-panel]', env.target);
    for (const item of [...common, 'frame 3,759', 'yard-folo-s', 'yard-folo-n', 'Custom glare', 'Disagreement at IoU 0.18 with glare on windshield.', '0.92']) {
      expect(panel.textContent, `panel: ${item}`).toContain(item);
    }
    expect(q('[data-proposal-count]', panel).textContent).toBe('3 boxes proposed → 2 current');
  });
});

describe('LabelJob gallery provenance filters and tiles', () => {
  it('omits video reason/split controls on classic non-video jobs', async () => {
    await openJobPage(env, '/datasets/label/lb_51d0');
    expect([
      Boolean(selectByAria('Filter images by class', env.target)), selectByAria('Filter images by clip', env.target),
      selectByAria('Filter images by selection reason', env.target), selectByAria('Filter images by split role', env.target),
      env.target.querySelector('[data-provenance-badge]'), env.target.querySelector('[data-confirm-empty]'),
    ]).toEqual([true, null, null, null, null, null]);
  });

  it('filters provenance jobs by reason and split role, shows confirm-empty tile mark, and clears filters', async () => {
    const fixture = makeVideoJobFixture(false);
    wireVideoJob(fixture);

    env.mount(() => <LabelTile img={fixture.images[1]!} jobId={fixture.job.id} classes={fixture.job.classes} boxes density="m" />);
    const tileBadge = q('[data-provenance-badge]', env.target).textContent ?? '';
    expect([q('[data-confirm-empty]', env.target).textContent, tileBadge.includes('dashcam-01.mp4'), tileBadge.includes('00:45.5')]).toEqual(['0 boxes · confirm empty', true, true]);

    await openJobPage(env, `/datasets/label/${fixture.job.id}`);
    const reasonSel = selectByAria('Filter images by selection reason', env.target)!, splitSel = selectByAria('Filter images by split role', env.target)!;
    const clipSel = selectByAria('Filter images by clip', env.target)!;
    expect([
      [...reasonSel.options].map((o) => o.textContent),
      [...splitSel.options].map((o) => o.textContent),
      [...clipSel.options].map((o) => o.textContent),
    ]).toEqual([
      ['All reasons', 'Uncertain', 'Disappeared', 'Disagreement', 'Empty frame', 'Untouched test'],
      ['All splits', 'Train', 'Val', 'Untouched test'],
      ['All clips', 'dashcam-01.mp4', 'dashcam-02.mp4', 'holdout-03.mp4'],
    ]);

    const statusAll = () => qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]', env.target).find((b) => b.textContent?.startsWith('All'))?.textContent;
    expect(statusAll()).toBe('All4');
    setSelect(clipSel, 'dashcam-01.mp4'); expect([router.route.query.get('clip'), statusAll()]).toEqual(['dashcam-01.mp4', 'All2']);
    setSelect(clipSel, ''); expect([router.route.query.has('clip'), statusAll()]).toEqual([false, 'All4']);

    router.go(`/datasets/label/${fixture.job.id}?show=unreviewed`, { replace: true }); flushSync();
    expect(qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]', env.target).find((b) => b.textContent?.startsWith('To review'))!.getAttribute('aria-checked')).toBe('true');
    router.go(`/datasets/label/${fixture.job.id}`, { replace: true }); flushSync();

    setSelect(reasonSel, 'uncertain'); expect([router.route.query.get('reason'), statusAll()]).toEqual(['uncertain', 'All2']);
    setSelect(splitSel, 'val'); expect([router.route.query.get('split'), statusAll()]).toEqual(['val', 'All1']);

    router.go(`/datasets/label/${fixture.job.id}?reason=uncertain&split=val&image=v3`, { replace: true }); flushSync();
    await until(() => editor()?.open && editor()?.querySelector('.ed'), 'filtered editor open');
    expect([q('.pos', editor()!).textContent?.trim(), byAria('Previous image').disabled, byAria('Next image').disabled]).toEqual(['1 of 1', true, true]);
    click(byAria('Close')); await until(() => !editor()?.open, 'filtered editor closed');

    setSelect(splitSel, 'test');
    await until(() => button('Show all', env.target), 'empty filter');
    expect(text(env.target)).toMatch(/Uncertain.*Untouched test/);
    click(button('Show all', env.target));
    await until(() => !router.route.query.has('reason') && !router.route.query.has('split'), 'filters cleared');
    expect(statusAll()).toBe('All4');
  });
});

describe('Editor provenance inspection and model-proposal review', () => {
  it('shows ProvenancePanel, confirms empty model frames, approves proposals, and saves missed boxes', async () => {
    const fixture = makeVideoJobFixture(false), { store, reviewSpy, updateSpy } = wireVideoJob(fixture);

    await openEditor(env, 'v1', fixture.job.id);
    const panelTxt = q('[data-provenance-panel]', editor()!).textContent ?? '';
    expect([panelTxt.includes('dashcam-01.mp4'), panelTxt.includes('folo-n'), q('[data-proposal-count]', editor()!).textContent, Boolean(inEditor('Approve proposals')), inEditor('Looks right'), footer().includes('Proposals right?')])
      .toEqual([true, true, '1 box proposed · 1 current', true, undefined, true]);

    click(inEditor('Approve proposals'));
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v1', true, expect.any(String)));
    expect(store.find((i) => i.id === 'v1')).toMatchObject({ reviewed: true, source: 'model' });
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v2'));
    await loadEditorImage();

    expect([q('[data-proposal-count]', editor()!).textContent, Boolean(inEditor('Confirm empty frame')), footer().includes('No boxes proposed.')])
      .toEqual(['0 boxes proposed · 0 current', true, true]);
    addBox();
    expect([q('[data-proposal-count]', editor()!).textContent, Boolean(inEditor('Save')), inEditor('Confirm empty frame')]).toEqual(['0 boxes proposed → 1 current', true, undefined]);
    click(inEditor('Discard')); expect(inEditor('Confirm empty frame')).toBeDefined();

    click(inEditor('Confirm empty frame'));
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v2', true, expect.any(String)));
    expect(store.find((i) => i.id === 'v2')).toMatchObject({ reviewed: true, source: 'model', boxes: [] });
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v3'));
    await loadEditorImage();

    addBox(); click(inEditor('Save'));
    await vi.waitFor(() => expect(updateSpy).toHaveBeenCalledWith(fixture.job.id, 'v3', expect.any(Array), expect.any(String)));
    expect(store.find((i) => i.id === 'v3')).toMatchObject({ reviewed: true, source: 'manual' });
    expect(store.find((i) => i.id === 'v3')!.boxes).toHaveLength(2);

    pressKey('j');
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v4'));
    await loadEditorImage();
    expect([q('[data-provenance-panel]', editor()!).textContent?.includes('Untouched test'), pressKey('Enter').defaultPrevented]).toEqual([true, true]);
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v4', true, expect.any(String)));
  });

  it('omits ProvenancePanel on classic non-video images', async () => {
    await openEditor(env, '23', 'lb_51d0');
    expect([editor()!.querySelector('[data-provenance-panel]'), Boolean(inEditor('Looks right'))]).toEqual([null, true]);
  });
});

describe('DatasetDialog leakage-safe options and live preview', () => {
  const preview = (over: Partial<LabelSplitSummary> = {}): LabelSplitSummary => ({
    strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4, train_images: 2, val_images: 1, test_images: 1,
    excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0, ...over,
  });
  const unreviewed = () => preview({ eligible_images: 0, train_images: 0, val_images: 0, test_images: 0, excluded_unreviewed: 4 });
  const requestedSplit = (req: LabelDatasetRequest) => ({ strategy: req.split_strategy ?? 'temporal_blocks', reviewed_only: !!req.reviewed_only });
  const createBtn = () => q<HTMLButtonElement>('dialog[open] footer button[type="submit"]');
  const strategyButton = (name: string) => qa<HTMLButtonElement>('dialog[open] [aria-label="Split strategy"] [role="radio"]').find((b) => b.textContent?.trim() === name)!;
  const switchByLabel = (label: string) => qa('dialog[open] label.switch').find((el) => el.textContent?.includes(label))?.querySelector<HTMLInputElement>('input[type="checkbox"]') ?? null;

  it('defaults video jobs to reviewed_only + temporal_blocks, shows live preview, blocks 0-train export, and exports configured request', async () => {
    const openWithPreview = (reviewed: boolean, id: string, response: LabelSplitSummary) => {
      const fixture = makeVideoJobFixture(reviewed), previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(response);
      const createSpy = vi.spyOn(hub.api, 'createLabelDataset').mockResolvedValue({
        id, name: 'dashcam-active', path: `/data/${id}`, format: 'yolo', classes: fixture.job.classes, created: new Date().toISOString(), splits: { train: 2, val: 1, test: 1 },
      } satisfies Dataset);
      const oncreated = vi.fn();
      env.open(DatasetDialog, { open: true, ...fixture, oncreated });
      return { previewSpy, createSpy, oncreated, job: fixture.job };
    };

    const { previewSpy, createSpy } = openWithPreview(false, 'ds_video_1', {
      ...unreviewed(), guard_gap_s: 15, dedup_dhash_distance: 6, min_cross_split_gap_s: null, min_cross_split_dhash_distance: null,
      warnings: ['Excluded 4 unreviewed images because reviewed_only is enabled.', 'No training images remain after filtering; review more frames or adjust split settings before exporting.'],
    });
    expect([
      undescribedFields(document), switchByLabel('Reviewed truth only')?.checked,
      q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent,
      Boolean(document.querySelector('[data-temporal-options]')), switchByLabel('Local motion check')?.checked,
    ]).toEqual([[], true, 'Temporal blocks', true, true]);

    const valClipBtn = q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]'), testClipSame = q<HTMLButtonElement>('[data-test-clip="dashcam-02.mp4"]');
    const testClipOther = q<HTMLButtonElement>('[data-test-clip="holdout-03.mp4"]');
    expect(testClipSame.disabled).toBe(false);
    click(valClipBtn); expect([valClipBtn.getAttribute('aria-pressed'), testClipSame.disabled]).toEqual(['true', true]);
    click(testClipOther); expect([testClipOther.getAttribute('aria-pressed'), q<HTMLButtonElement>('[data-val-clip="holdout-03.mp4"]').disabled]).toEqual(['true', true]);

    await until(() => q('[data-preview-warnings]').textContent?.includes('Excluded 4 unreviewed'), 'zero-train preview');
    expect([q('[data-preview-train]').textContent?.includes('0'), q('[data-preview-exclusions]').textContent?.includes('4 unreviewed'), createBtn().disabled, /No reviewed training images/.test(text(q('dialog[open] footer')))])
      .toEqual([true, true, true, true]);
    submitForm(); await settle(); expect(createSpy).not.toHaveBeenCalled();

    env.resetSubcase();
    const ready = openWithPreview(true, 'ds_video_2', preview({
      total_images: 6, eligible_images: 5, excluded_unlabeled: 1, excluded_guard_gap: 1, excluded_near_duplicates: 1,
      guard_gap_s: 15, dedup_dhash_distance: 6, train_clips: ['dashcam-01.mp4'], val_clips: ['dashcam-02.mp4'], test_clips: ['holdout-03.mp4'],
      min_cross_split_gap_s: 18.5, min_cross_split_dhash_distance: 11, warnings: ['Excluded 1 near-duplicate image (protecting reserved test first).'],
    }));
    await until(() => q('[data-preview-audit]').textContent?.includes('18.5s gap'), 'ready preview');
    expect([
      q('[data-preview-train]').textContent, q('[data-preview-val]').textContent, q('[data-preview-test]').textContent,
      q('[data-preview-exclusions]').textContent, q('[data-min-dhash]').textContent, q('[data-preview-warnings]').textContent, createBtn().disabled,
    ]).toEqual([
      expect.stringContaining('2'), expect.stringContaining('1'), expect.stringContaining('1'),
      expect.stringMatching(/1 unlabeled.*1 guard gap.*1 near-duplicates/), 'dHash 11 bits', expect.stringContaining('near-duplicate'), false,
    ]);

    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]'));
    click(q<HTMLButtonElement>('[data-test-clip="holdout-03.mp4"]'));
    await until(() => ready.previewSpy.mock.calls.some(([, req]) => req.test_clips?.includes('holdout-03.mp4')), 'preview with clips');
    submitForm(); await vi.waitFor(() => expect(ready.oncreated).toHaveBeenCalled());
    expect(ready.createSpy).toHaveBeenCalledWith(ready.job.id, {
      name: 'dashcam-active', val_fraction: 0.2, reviewed_only: true, split_strategy: 'temporal_blocks',
      guard_gap_s: 15, dedup_dhash_distance: 6, dedup_local_luma: true, val_clips: ['dashcam-02.mp4'], test_clips: ['holdout-03.mp4'],
    });
    expect(previewSpy.mock.calls.length).toBeGreaterThan(0);
  });

  it('aborts stale preview requests and sends null when guard gap or dHash inputs are cleared', async () => {
    const fixture = makeVideoJobFixture(true), firstGate = deferred<LabelSplitSummary>(), signals: AbortSignal[] = [];
    const previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req, signal) => {
      if (signal) signals.push(signal);
      if (signals.length === 1) return firstGate.promise;
      return Promise.resolve(preview({ ...requestedSplit(req), train_images: 3, test_images: 0, guard_gap_s: req.guard_gap_s ?? null, dedup_dhash_distance: req.dedup_dhash_distance ?? null }));
    });
    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated: noop });
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    click(switchByLabel('Reviewed truth only')!);
    expect(signals[0]!.aborted).toBe(true);
    await until(() => q('[data-preview-train]').textContent?.includes('3'), 'second preview landed');
    firstGate.resolve(unreviewed()); await settle();
    expect(q('[data-preview-train]').textContent).toContain('3');
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-gap"]'), '');
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-dedup"]'), '');
    await until(() => previewSpy.mock.calls.some(([, req]) => req.guard_gap_s === null && req.dedup_dhash_distance === null), 'cleared numeric preview');
  });

  it('preserves classic non-video defaults and minimal export payload', async () => {
    const job = await hub.api.labelJob('lb_51d0'), images = (await hub.api.labelImages('lb_51d0', { limit: 50 })).images;
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset'), oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job, images, oncreated });
    expect([switchByLabel('Reviewed truth only')?.checked, q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent, document.querySelector('[data-temporal-options]')])
      .toEqual([false, 'Random', null]);
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'classic preview');
    submitForm(); await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(createSpy).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: 0.2 });

    env.resetSubcase();
    const guardSys = await hub.api.system(), guardedCreateSpy = vi.spyOn(hub.api, 'createLabelDataset'), guardedDone = vi.fn();
    const lateBmp = encodeRgbaToBmp24(new Uint8Array([10, 20, 30, 255]), 1, 1);
    const addedLate = await hub.api.addLabelImages('lb_51d0', [new File([lateBmp], 'late_holdout.bmp', { type: 'image/bmp' })], undefined, [{ file: 'late_holdout.bmp', provenance: { clip: 'late.mp4', split_hint: 'test' } }]);
    expect(addedLate.added).toHaveLength(1);
    env.open(DatasetDialog, { open: true, job, images, system: guardSys, oncreated: guardedDone });
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'guarded classic preview');
    submitForm();
    await until(() => q('dialog[open] [role="alert"]')?.textContent?.match(/reserved untouched test/i), 'atomic server rejection');
    expect(guardedCreateSpy).toHaveBeenCalledWith('lb_51d0', expect.objectContaining({ val_fraction: 0.2, refuse_discarding_test_holdout: true }));
    expect(guardedDone).not.toHaveBeenCalled();

    env.resetSubcase();
    env.open(DatasetDialog, { open: true, job, images: [makeLabelImage({ id: 'm1', status: 'labeled', source: 'model', reviewed: false })], oncreated: noop });
    expect([switchByLabel('Reviewed truth only')?.checked, q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent, document.querySelector('[data-temporal-options]')])
      .toEqual([true, 'Random', null]);
  });

  it('gates Create when reviewed_only + temporal_blocks warns of unreviewed reserved test frames and unblocks on Random', async () => {
    const fixture = makeVideoJobFixture(true);
    const mixedImages = fixture.images.map((im) => (im.provenance?.split_hint === 'test' ? { ...im, reviewed: false } : im));
    const previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation(async (_id, req) => preview({
      ...requestedSplit(req), eligible_images: 3, test_images: 0, excluded_unreviewed: req.reviewed_only ? 1 : 0,
      ...(req.reviewed_only && req.split_strategy === 'temporal_blocks'
        ? { warnings: ['1 reserved untouched test frame(s) are still unreviewed (holdout.jpg); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.'] }
        : {}),
    }));
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset');

    env.open(DatasetDialog, { open: true, job: fixture.job, images: mixedImages, oncreated: noop });
    await until(() => q('[data-preview-warnings]').textContent?.includes('reserved untouched test frame'), 'reserved test warning');
    expect([createBtn().disabled, /reserved untouched test frame/i.test(q('dialog[open] footer .why').textContent ?? '')]).toEqual([true, true]);

    const randRadio = strategyButton('Random'), tempRadio = strategyButton('Temporal blocks');
    click(randRadio);
    await until(() => previewSpy.mock.calls.some(([, r]) => r.split_strategy === 'random'), 'random preview requested');
    expect([
      /1 reserved untouched test frame/i.test(document.querySelector('[data-random-holdout-warning]')?.textContent ?? ''),
      createBtn().disabled, /Confirm retiring the untouched test holdout/i.test(q('dialog[open] footer .why').textContent ?? ''), createSpy.mock.calls.length,
    ]).toEqual([true, true, true, 0]);

    const prevFeats = hub.features;
    hub.features = ['agent_labeling', 'label_provenance', 'label_video_splits', 'label_random_holdout_guard'];
    try {
      const retireSwitch = () => switchByLabel('Retire untouched test holdout and export with Random split')!;
      click(tempRadio); click(randRadio);
      await until(() => previewSpy.mock.calls.some(([, r]) => r.split_strategy === 'random' && r.refuse_discarding_test_holdout === true), 'arms guard before opt-in');
      click(retireSwitch());
      await until(() => !createBtn().disabled && previewSpy.mock.calls.at(-1)?.[1]?.refuse_discarding_test_holdout !== true, 'opt-in unlocks and omits guard');
      click(tempRadio); click(randRadio);
      await until(() => createBtn().disabled && !retireSwitch().checked, 'switching resets consent');
      expect(createSpy).not.toHaveBeenCalled();
    } finally { hub.features = prevFeats; }

    env.resetSubcase();
    const noTestImages = fixture.images.filter((im) => im.provenance?.split_hint !== 'test');
    vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(preview({ strategy: 'random', total_images: 3, eligible_images: 3, test_images: 0 }));
    env.open(DatasetDialog, { open: true, job: fixture.job, images: noTestImages, oncreated: noop });
    await until(() => !createBtn().disabled, 'initial temporal preview');
    click(strategyButton('Random'));
    await until(() => !!document.querySelector('[data-random-holdout-warning]'), 'video random warns');
    expect([/clip boundaries/i.test(document.querySelector('[data-random-holdout-warning]')?.textContent ?? ''), createBtn().disabled]).toEqual([true, true]);
    click(switchByLabel('Retire untouched test holdout and export with Random split')!);
    await until(() => !createBtn().disabled, 'opt-in unlocks random');

    env.resetSubcase();
    const loadingPreviewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(preview());
    const loadProps = deep<DatasetDialogProps>({ open: true, job: fixture.job, images: [], imagesLoading: true, oncreated: noop });
    env.open(DatasetDialog, loadProps); flushSync();
    expect([createBtn().disabled, /Loading job images/i.test(q('dialog[open] footer .why').textContent ?? ''), loadingPreviewSpy.mock.calls.length]).toEqual([true, true, 0]);
    loadProps.images = fixture.images; loadProps.imagesLoading = false; flushSync();
    await until(() => loadingPreviewSpy.mock.calls.length === 1 && !createBtn().disabled, 'loaded video defaults');
    expect(loadingPreviewSpy.mock.calls[0]?.[1]).toMatchObject({ reviewed_only: true, split_strategy: 'temporal_blocks' });

    for (const [imgs, reason, diag] of [
      [fixture.images, 'reserved untouched test frames', 'legacy reserved test block'],
      [noTestImages, 'cannot enforce temporal splits for video jobs', 'legacy video job block'],
    ] as const) {
      env.resetSubcase();
      vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValue(new ApiError(404, 'not_found', 'legacy'));
      env.open(DatasetDialog, { open: true, job: fixture.job, images: imgs, oncreated: noop });
      await until(() => q('dialog[open] footer .why').textContent?.includes(reason), diag);
      expect(createBtn().disabled, diag).toBe(true);
    }

    env.resetSubcase();
    vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(preview({ train_images: 3, test_images: 0, warnings: ["Explicit val_clips moved clip 'reserved untouched test frames.mp4' from test hint into val."] }));
    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated: noop });
    await until(() => q('[data-preview-train]').textContent?.includes('3'), 'override preview');
    expect(createBtn().disabled).toBe(false);
  });

  it('handles legacy servers without label_video_splits, mid-open proposal arrival, stale/error preview gating, clip pruning, and bad numeric input', async () => {
    const job = await hub.api.labelJob('lb_51d0'), plainImages = (await hub.api.labelImages('lb_51d0', { limit: 10 })).images;
    const prevFeatures = hub.features; hub.features = ['label'];
    try {
      const pSpy = vi.spyOn(hub.api, 'previewLabelDataset'), cSpy = vi.spyOn(hub.api, 'createLabelDataset'), oncreated = vi.fn();
      env.open(DatasetDialog, { open: true, job, images: plainImages, oncreated });
      expect([switchByLabel('Reviewed truth only'), Boolean(document.querySelector('[data-preview-legacy]')), pSpy.mock.calls.length, createBtn().disabled]).toEqual([null, true, 0, false]);
      submitForm(); await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
      expect(cSpy).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: 0.2 });

      env.resetSubcase(); hub.features = ['label'];
      env.open(DatasetDialog, { open: true, job, images: [makeLabelImage({ id: 'm_unrev', status: 'labeled', source: 'model', reviewed: false })], oncreated: noop });
      expect([createBtn().disabled, /cannot enforce Reviewed truth only/i.test(q('dialog[open] footer .why').textContent ?? '')]).toEqual([true, true]);
    } finally { hub.features = prevFeatures; }

    env.resetSubcase();
    const p404 = vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValue(new ApiError(404, 'not_found', 'no preview'));
    const c404 = vi.spyOn(hub.api, 'createLabelDataset'), done404 = vi.fn();
    env.open(DatasetDialog, { open: true, job, images: plainImages, oncreated: done404 });
    await until(() => !!document.querySelector('[data-preview-legacy]'), '404 legacy fallback');
    click(q<HTMLButtonElement>('dialog[open] [aria-label="Validation share"] [role="radio"]:not([aria-checked="true"])')); await settle();
    expect([p404.mock.calls.length, switchByLabel('Reviewed truth only'), createBtn().disabled]).toEqual([1, null, false]);
    submitForm(); await vi.waitFor(() => expect(done404).toHaveBeenCalled());
    expect(c404).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: expect.any(Number) });

    env.resetSubcase();
    const openProps = deep<DatasetDialogProps>({ open: true, job, images: plainImages, oncreated: noop });
    env.open(DatasetDialog, openProps);
    await until(() => !createBtn().disabled, 'classic ready');
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(false);
    openProps.images = [...plainImages, makeLabelImage({ id: 'late_prop', status: 'labeled', source: 'model', reviewed: false })]; flushSync();
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(true);

    env.resetSubcase();
    const vid = makeVideoJobFixture(false);
    vi.spyOn(hub.api, 'previewLabelDataset')
      .mockResolvedValueOnce(unreviewed())
      .mockRejectedValueOnce(new ApiError(503, 'unavailable', 'temporary backend hiccup'))
      .mockImplementation(async (_id, req) => preview({ ...requestedSplit(req), train_images: 3, test_images: 0 }));
    env.open(DatasetDialog, { open: true, job: vid.job, images: vid.images, oncreated: noop });
    await until(() => q('dialog[open] footer .why').textContent?.includes('No reviewed training images'), 'initial zero-train');
    click(switchByLabel('Reviewed truth only')!);
    await until(() => !!document.querySelector('[data-preview-error]'), 'transient preview error');
    const errWhy = q('dialog[open] footer .why').textContent ?? '';
    expect([createBtn().disabled, /Split preview failed/i.test(errWhy), /No reviewed training images/i.test(errWhy)]).toEqual([true, true, false]);
    click(q<HTMLButtonElement>('[data-preview-retry]'));
    await until(() => !createBtn().disabled && q('[data-preview-train]').textContent?.includes('3'), 'retry recovered');

    env.resetSubcase();
    const revVid = makeVideoJobFixture(true), gate = deferred<LabelSplitSummary>();
    const clipPreview = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValueOnce(preview()).mockReturnValueOnce(gate.promise).mockImplementation(async () => preview());
    const requests = clipPreview.mock.calls;
    const clipProps = deep<DatasetDialogProps>({ open: true, job: revVid.job, images: revVid.images, oncreated: noop });
    env.open(DatasetDialog, clipProps);
    await until(() => !createBtn().disabled, 'initial valid preview');
    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]'));
    expect([createBtn().disabled, /Checking split preview/i.test(q('dialog[open] footer .why').textContent ?? '')]).toEqual([true, true]);
    gate.resolve(preview()); await until(() => !createBtn().disabled, 'clip preview settled');
    clipProps.images = revVid.images.filter((im) => im.provenance?.clip !== 'dashcam-02.mp4').map((im, idx) => (idx === 0 ? { ...im, reviewed: false } : im)); flushSync();
    await until(() => requests.length >= 3, 'pruned clip preview');
    expect(requests.at(-1)?.[1].val_clips).toBeUndefined();

    const beforeSwapCalls = requests.length;
    clipProps.images = clipProps.images!.map((im, idx) => (idx === 0 ? { ...im, reviewed: true } : im.provenance?.split_hint === 'test' ? { ...im, reviewed: false } : im)); flushSync();
    await until(() => requests.length > beforeSwapCalls, 'same-count review swap refreshes preview');

    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-dedup"]'), '1.5');
    expect([createBtn().disabled, /Fix the split settings first/i.test(q('dialog[open] footer .why').textContent ?? '')]).toEqual([true, true]);
  });
});
