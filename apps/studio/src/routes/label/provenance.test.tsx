// @vitest-environment happy-dom
// Tests for video active-learning provenance UI: helpers, ProvenanceBadge/Panel, gallery filters, editor proposal review, and leakage-safe DatasetDialog preview.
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
import { addBox, button, byAria, chooseOpt, click, deferred, editor, footer, inEditor, loadEditorImage, makeLabelImage, openEditor, openJobPage, pressKey, q, qa, settle, submitForm, text, typeInput, until, useLabelDom } from './testHelpers';

const env = useLabelDom(), noop = () => {};
const selectByAria = (label: string, root: ParentNode = document) => root.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`);
const makeProv = (over: Partial<LabelImageProvenance> = {}): LabelImageProvenance => ({
  clip: 'dashcam-01.mp4', timestamp_ms: 65_400, frame_index: 1962, model_id: 'm_fasteners_s', model_name: 'folo-s',
  reasons: ['uncertain'], detail: 'Low-confidence car box (0.31) near occlusion.', score: 0.87, proposed_boxes: 2, split_hint: 'train', ...over,
});

function makeVideoJobFixture(reviewed = false): { job: LabelJob; images: LabelImage[] } {
  const frame = (id: string, file: string, boxes: LabelImage['boxes'], m: Partial<LabelImageProvenance>) =>
    makeLabelImage({ id, file, status: 'labeled', source: 'model', reviewed, boxes, provenance: makeProv({ proposed_boxes: boxes.length, ...m }) });
  const images = [
    frame('v1', 'dashcam-01_00010.jpg', [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 100 }], { timestamp_ms: 10_000, frame_index: 300, reasons: ['uncertain', 'disagreement'], compare_model_id: 'm_baseline_n', compare_model_name: 'folo-n', detail: 'Disagree on bolt.', score: 0.94 }),
    frame('v2', 'dashcam-01_00045.jpg', [], { timestamp_ms: 45_500, frame_index: 1365, reasons: ['empty_frame', 'disappeared'], detail: 'Disappeared.', score: 0.82 }),
    frame('v3', 'dashcam-02_00020.jpg', [{ class: 1, x1: 40, y1: 30, x2: 140, y2: 110 }], { clip: 'dashcam-02.mp4', timestamp_ms: 20_000, frame_index: 600, split_hint: 'val', detail: 'Borderline.', score: 0.71 }),
    frame('v4', 'holdout-03_00015.jpg', [{ class: 0, x1: 60, y1: 50, x2: 160, y2: 130 }], { clip: 'holdout-03.mp4', timestamp_ms: 15_200, frame_index: 456, split_hint: 'test', reasons: ['representative_holdout'], detail: 'Holdout.', score: 0.5 }),
  ];
  const job: LabelJob = {
    id: 'lb_video_1', name: 'dashcam-active', classes: ['bolt', 'nut'], instructions: 'Check hard video frames.', created: new Date().toISOString(), status: 'idle',
    counts: { images: images.length, pending: 0, labeled: images.length, failed: 0, boxes: images.reduce((n, i) => n + i.boxes.length, 0) },
    run: null, usage: { calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null }, dataset_id: null,
  };
  return { job, images };
}

function wireVideoJob(fixture: { job: LabelJob; images: LabelImage[] }) {
  const store = fixture.images.map((i) => ({ ...i, boxes: i.boxes.map((b) => ({ ...b })) }));
  vi.spyOn(env.api, 'labelJob').mockImplementation(async () => ({ ...fixture.job, counts: { images: store.length, pending: store.filter((i) => i.status === 'pending').length, labeled: store.filter((i) => i.status === 'labeled').length, failed: store.filter((i) => i.status === 'failed').length, boxes: store.reduce((n, i) => n + i.boxes.length, 0) } }));
  vi.spyOn(env.api, 'labelImages').mockImplementation(async (_id, qOpts) => { const filtered = qOpts?.ids ? store.filter((i) => qOpts.ids!.includes(i.id)) : store; return { total: filtered.length, images: filtered.map((i) => ({ ...i })) }; });
  vi.spyOn(env.api, 'labelEvents').mockImplementation(() => noop);
  vi.spyOn(env.api, 'labelLogs').mockResolvedValue({ lines: [] });
  const reviewSpy = vi.spyOn(env.api, 'reviewLabelImage').mockImplementation(async (_j, id, reviewed) => { const f = store.find((i) => i.id === id)!; f.reviewed = reviewed; return { ...f }; });
  const updateSpy = vi.spyOn(env.api, 'updateLabelImage').mockImplementation(async (_j, id, boxes) => { const f = store.find((i) => i.id === id)!; f.boxes = boxes; f.status = 'labeled'; f.source = 'manual'; f.reviewed = true; return { ...f }; });
  return { store, reviewSpy, updateSpy };
}

describe('Provenance badges, gallery filters, and editor proposal review', () => {
  it('formats provenance helpers, renders ProvenanceBadge/Panel, and filters gallery tiles', async () => {
    expect([0, -50, 1_240, 59_960, 65_400, 3_661_500].map(formatTimestampMs)).toEqual(['00:00.0', '00:00.0', '00:01.2', '01:00.0', '01:05.4', '01:01:01.5']);
    expect(['uncertain', 'empty_frame', 'representative_holdout', 'motion_blur', '   '].map(reasonLabel)).toEqual(['Uncertain', 'Empty frame', 'Untouched test', 'Motion blur', 'Selected']);
    expect([splitHintLabel('test'), hasVideoProvenance([makeLabelImage()]), hasVideoProvenance([makeLabelImage({ provenance: makeProv() })])]).toEqual(['Untouched test', false, true]);

    const prov = makeProv({ clip: 'yard-cam-04.mp4', timestamp_ms: 125_300, frame_index: 3759, model_name: 'yard-folo-s', compare_model_name: 'yard-folo-n', reasons: ['uncertain', 'disagreement', 'custom_glare'], score: 0.92, proposed_boxes: 3, split_hint: 'test' });
    env.mount(() => <ProvenanceBadge provenance={prov} density="m" />);
    expect(q('[data-provenance-badge]', env.target).textContent).toContain('+1');
    env.mount(() => <ProvenancePanel provenance={prov} boxCount={2} />);
    expect(q('[data-proposal-count]', env.target).textContent).toBe('3 boxes proposed → 2 current');

    await openJobPage(env, '/datasets/label/lb_51d0');
    expect([Boolean(selectByAria('Filter images by class', env.target)), selectByAria('Filter images by clip', env.target), selectByAria('Filter images by selection reason', env.target)]).toEqual([true, null, null]);

    const fixture = makeVideoJobFixture(false); wireVideoJob(fixture);
    env.mount(() => <LabelTile img={fixture.images[1]!} jobId={fixture.job.id} classes={fixture.job.classes} boxes density="m" />);
    expect(q('[data-confirm-empty]', env.target).textContent).toBe('0 boxes · confirm empty');

    await openJobPage(env, `/datasets/label/${fixture.job.id}`);
    const reasonSel = selectByAria('Filter images by selection reason', env.target)!, splitSel = selectByAria('Filter images by split role', env.target)!, clipSel = selectByAria('Filter images by clip', env.target)!;
    const statusAll = () => qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]', env.target).find((b) => b.textContent?.startsWith('All'))?.textContent;
    chooseOpt(clipSel, 'dashcam-01.mp4'); expect([router.route.query.get('clip'), statusAll()]).toEqual(['dashcam-01.mp4', 'All2']);
    chooseOpt(clipSel, ''); chooseOpt(reasonSel, 'uncertain'); chooseOpt(splitSel, 'val');
    expect([router.route.query.get('reason'), router.route.query.get('split'), statusAll()]).toEqual(['uncertain', 'val', 'All1']);
    chooseOpt(splitSel, 'test'); await until(() => button('Show all', env.target), 'empty filter');
    click(button('Show all', env.target)); await until(() => !router.route.query.has('reason') && !router.route.query.has('split'), 'cleared');
    expect(statusAll()).toBe('All4');
  });

  it('reviews model proposals, confirms empty frames, saves missed boxes, and omits ProvenancePanel on classic jobs', async () => {
    const fixture = makeVideoJobFixture(false), { store, reviewSpy, updateSpy } = wireVideoJob(fixture);
    await openEditor(env, 'v1', fixture.job.id);
    expect([q('[data-proposal-count]', editor()!).textContent, Boolean(inEditor('Approve proposals')), footer().includes('Proposals right?')]).toEqual(['1 box proposed · 1 current', true, true]);
    click(inEditor('Approve proposals')); await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v1', true, expect.any(String)));
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v2')); await loadEditorImage();

    expect([Boolean(inEditor('Confirm empty frame')), footer().includes('No boxes proposed.')]).toEqual([true, true]);
    addBox(); expect(q('[data-proposal-count]', editor()!).textContent).toBe('0 boxes proposed → 1 current');
    click(inEditor('Discard')); click(inEditor('Confirm empty frame'));
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v3')); await loadEditorImage();
    addBox(); click(inEditor('Save')); await vi.waitFor(() => expect(updateSpy).toHaveBeenCalledWith(fixture.job.id, 'v3', expect.any(Array), expect.any(String)));
    expect(store.find((i) => i.id === 'v3')).toMatchObject({ reviewed: true, source: 'manual' });
    pressKey('j'); await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v4')); await loadEditorImage();
    expect(pressKey('Enter').defaultPrevented).toBe(true); await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v4', true, expect.any(String)));

    env.resetSubcase(); await openEditor(env, '23', 'lb_51d0');
    expect([editor()!.querySelector('[data-provenance-panel]'), Boolean(inEditor('Looks right'))]).toEqual([null, true]);
  });
});

describe('DatasetDialog leakage-safe options and live preview', () => {
  const preview = (over: Partial<LabelSplitSummary> = {}): LabelSplitSummary => ({
    strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4, train_images: 2, val_images: 1, test_images: 1,
    excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0, ...over,
  });
  const unreviewed = () => preview({ eligible_images: 0, train_images: 0, val_images: 0, test_images: 0, excluded_unreviewed: 4 });
  const reqSplit = (req: LabelDatasetRequest) => ({ strategy: req.split_strategy ?? 'temporal_blocks', reviewed_only: !!req.reviewed_only });
  const createBtn = () => q<HTMLButtonElement>('dialog[open] footer button[type="submit"]');
  const strategyBtn = (name: string) => qa<HTMLButtonElement>('dialog[open] [aria-label="Split strategy"] [role="radio"]').find((b) => b.textContent?.trim() === name)!;
  const switchByLabel = (label: string) => qa('dialog[open] label.switch').find((el) => el.textContent?.includes(label))?.querySelector<HTMLInputElement>('input[type="checkbox"]') ?? null;

  it('defaults video jobs to reviewed_only + temporal_blocks, blocks 0-train, aborts stale previews, and exports clips', async () => {
    const fixture = makeVideoJobFixture(false);
    vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue({ ...unreviewed(), guard_gap_s: 15, dedup_dhash_distance: 6, warnings: ['Excluded 4 unreviewed images.'] });
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset');
    env.open(DatasetDialog, { open: true, ...fixture, oncreated: noop });
    expect([undescribedFields(document), switchByLabel('Reviewed truth only')?.checked, q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent]).toEqual([[], true, 'Temporal blocks']);
    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]')); expect(q<HTMLButtonElement>('[data-test-clip="dashcam-02.mp4"]').disabled).toBe(true);
    await until(() => q('[data-preview-warnings]').textContent?.includes('Excluded 4 unreviewed'), '0-train preview');
    expect(createBtn().disabled).toBe(true); submitForm(); await settle(); expect(createSpy).not.toHaveBeenCalled();

    env.resetSubcase();
    const revFix = makeVideoJobFixture(true), firstGate = deferred<LabelSplitSummary>(), signals: AbortSignal[] = [];
    const pSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req, signal) => {
      if (signal) signals.push(signal);
      if (signals.length === 1) return firstGate.promise;
      return Promise.resolve(preview({ ...reqSplit(req), min_cross_split_gap_s: 18.5, min_cross_split_dhash_distance: 11 }));
    });
    const cSpy = vi.spyOn(hub.api, 'createLabelDataset').mockResolvedValue({ id: 'ds_v2', name: 'dashcam-active', path: '/data/ds_v2', format: 'yolo', classes: revFix.job.classes, created: new Date().toISOString(), splits: { train: 2, val: 1, test: 1 } } satisfies Dataset);
    const oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, ...revFix, oncreated });
    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]')); click(q<HTMLButtonElement>('[data-test-clip="holdout-03.mp4"]'));
    expect(signals[0]!.aborted).toBe(true); firstGate.resolve(unreviewed());
    await until(() => q('[data-preview-audit]').textContent?.includes('18.5s gap') && !createBtn().disabled, 'ready preview');
    submitForm(); await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(cSpy).toHaveBeenCalledWith(revFix.job.id, expect.objectContaining({ reviewed_only: true, split_strategy: 'temporal_blocks', val_clips: ['dashcam-02.mp4'], test_clips: ['holdout-03.mp4'] }));
    expect(pSpy.mock.calls.length).toBeGreaterThan(1);
  });

  it('preserves classic defaults, guards reserved test holdout + random retirement, legacy servers, preview errors, and bad numeric input', async () => {
    const job = await hub.api.labelJob('lb_51d0'), plainImages = (await hub.api.labelImages('lb_51d0', { limit: 10 })).images;
    const guardSys = await hub.api.system(), createSpy = vi.spyOn(hub.api, 'createLabelDataset'), oncreated = vi.fn();
    env.open(DatasetDialog, { open: true, job, images: plainImages, oncreated });
    expect([switchByLabel('Reviewed truth only')?.checked, q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent]).toEqual([false, 'Random']);
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'classic preview');
    submitForm(); await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(createSpy).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: 0.2 });

    env.resetSubcase();
    const lateBmp = encodeRgbaToBmp24(new Uint8Array([10, 20, 30, 255]), 1, 1);
    await hub.api.addLabelImages('lb_51d0', [new File([lateBmp], 'late_holdout.bmp', { type: 'image/bmp' })], undefined, [{ file: 'late_holdout.bmp', provenance: { clip: 'late.mp4', split_hint: 'test' } }]);
    env.open(DatasetDialog, { open: true, job, images: plainImages, system: guardSys, oncreated: noop });
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'guarded preview');
    submitForm(); await until(() => q('dialog[open] [role="alert"]')?.textContent?.match(/reserved untouched test/i), 'server rejected');

    env.resetSubcase();
    const fixture = makeVideoJobFixture(true), mixedImages = fixture.images.map((im) => (im.provenance?.split_hint === 'test' ? { ...im, reviewed: false } : im));
    vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation(async (_id, req) => preview({
      ...reqSplit(req), eligible_images: 3, test_images: 0, excluded_unreviewed: req.reviewed_only ? 1 : 0,
      ...(req.reviewed_only && req.split_strategy === 'temporal_blocks' ? { warnings: ['1 reserved untouched test frame(s) are still unreviewed.'] } : {}),
    }));
    env.open(DatasetDialog, { open: true, job: fixture.job, images: mixedImages, oncreated: noop });
    await until(() => q('[data-preview-warnings]').textContent?.includes('reserved untouched test frame'), 'reserved warning');
    expect(createBtn().disabled).toBe(true);
    click(strategyBtn('Random'));
    await until(() => !!document.querySelector('[data-random-holdout-warning]'), 'random warning');
    expect(createBtn().disabled).toBe(true);
    click(switchByLabel('Retire untouched test holdout and export with Random split')!);
    await until(() => !createBtn().disabled, 'opt-in unlocked');
    click(strategyBtn('Temporal blocks')); click(strategyBtn('Random'));
    await until(() => createBtn().disabled, 'switching resets consent');

    env.resetSubcase();
    const prevFeats = hub.features; hub.features = ['label'];
    try {
      env.open(DatasetDialog, { open: true, job, images: [makeLabelImage({ id: 'm_unrev', status: 'labeled', source: 'model', reviewed: false })], oncreated: noop });
      expect([createBtn().disabled, Boolean(document.querySelector('[data-preview-legacy]'))]).toEqual([true, true]);
    } finally { hub.features = prevFeats; }

    env.resetSubcase();
    const vid = makeVideoJobFixture(true);
    vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValueOnce(new ApiError(503, 'unavailable', 'hiccup')).mockResolvedValue(preview({ train_images: 3, test_images: 0 }));
    env.open(DatasetDialog, { open: true, job: vid.job, images: vid.images, oncreated: noop });
    await until(() => !!document.querySelector('[data-preview-error]'), 'preview error'); expect(createBtn().disabled).toBe(true);
    click(q<HTMLButtonElement>('[data-preview-retry]')); await until(() => !createBtn().disabled, 'retry recovered');
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-dedup"]'), '1.5');
    expect([createBtn().disabled, /Fix the split settings first/i.test(q('dialog[open] footer .why').textContent ?? '')]).toEqual([true, true]);
  });
});
