// @vitest-environment happy-dom
// Tests for video active-learning provenance UI: helpers, ProvenanceBadge/ProvenancePanel, gallery filters, editor model-proposal & empty-frame review, and leakage-safe DatasetDialog live preview.
import { deep, flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, hub } from '$lib/api/index';
import type { Dataset, LabelDatasetRequest, LabelImage, LabelImageProvenance, LabelJob, LabelSplitSummary } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { encodeRgbaToBmp24 } from '$lib/video/scanner';
import { undescribedFields } from '$lib/ui/fieldA11y';
import LabelJobPage from '../LabelJob';
import { DatasetDialog, type DatasetDialogProps } from './Dialogs';
import { LabelTile } from './ImagesArea';
import {
  formatTimestampMs, hasVideoProvenance, ProvenanceBadge, ProvenancePanel, reasonLabel, splitHintLabel,
} from './Provenance';
import {
  addBox, button, byAria, click, deferred, editor, footer, inEditor, loadEditorImage, makeLabelImage,
  openEditor, openJobPage, pressKey, q, qa, settle, submitForm, typeInput, until, useLabelDom,
} from './testHelpers';

const env = useLabelDom();
const noop = () => {};
const text = (root: ParentNode = document.body) => root.textContent ?? '';
const selectByAria = (label: string, root: ParentNode = document) =>
  root.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`);

function setSelect(el: HTMLSelectElement, value: string) {
  el.value = value;
  el.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

function makeProv(over: Partial<LabelImageProvenance> = {}): LabelImageProvenance {
  return {
    clip: 'dashcam-01.mp4',
    timestamp_ms: 65_400,
    frame_index: 1962,
    model_id: 'm_fasteners_s',
    model_name: 'folo-s',
    reasons: ['uncertain'],
    detail: 'Low-confidence car box (0.31) near occlusion.',
    score: 0.87,
    proposed_boxes: 2,
    split_hint: 'train',
    ...over,
  };
}

function makeVideoJobFixture(reviewed = false): { job: LabelJob; images: LabelImage[] } {
  const images: LabelImage[] = [
    makeLabelImage({
      id: 'v1', file: 'dashcam-01_00010.jpg', status: 'labeled', source: 'model', reviewed,
      boxes: [{ class: 0, x1: 20, y1: 20, x2: 120, y2: 100 }],
      provenance: makeProv({
        clip: 'dashcam-01.mp4', timestamp_ms: 10_000, frame_index: 300,
        reasons: ['uncertain', 'disagreement'],
        compare_model_id: 'm_baseline_n', compare_model_name: 'folo-n',
        detail: 'Primary and comparison models disagree on bolt box.',
        score: 0.94, proposed_boxes: 1, split_hint: 'train',
      }),
    }),
    makeLabelImage({
      id: 'v2', file: 'dashcam-01_00045.jpg', status: 'labeled', source: 'model', reviewed,
      boxes: [],
      provenance: makeProv({
        clip: 'dashcam-01.mp4', timestamp_ms: 45_500, frame_index: 1365,
        reasons: ['empty_frame', 'disappeared'],
        detail: 'Tracked object disappeared for 3 frames.',
        score: 0.82, proposed_boxes: 0, split_hint: 'train',
      }),
    }),
    makeLabelImage({
      id: 'v3', file: 'dashcam-02_00020.jpg', status: 'labeled', source: 'model', reviewed,
      boxes: [{ class: 1, x1: 40, y1: 30, x2: 140, y2: 110 }],
      provenance: makeProv({
        clip: 'dashcam-02.mp4', timestamp_ms: 20_000, frame_index: 600,
        reasons: ['uncertain'],
        detail: 'Borderline nut confidence 0.34.',
        score: 0.71, proposed_boxes: 1, split_hint: 'val',
      }),
    }),
    makeLabelImage({
      id: 'v4', file: 'holdout-03_00015.jpg', status: 'labeled', source: 'model', reviewed,
      boxes: [{ class: 0, x1: 60, y1: 50, x2: 160, y2: 130 }],
      provenance: makeProv({
        clip: 'holdout-03.mp4', timestamp_ms: 15_200, frame_index: 456,
        reasons: ['representative_holdout'],
        detail: 'Uniformly sampled representative holdout frame.',
        score: 0.5, proposed_boxes: 1, split_hint: 'test',
      }),
    }),
  ];
  const boxesCount = images.reduce((n, i) => n + i.boxes.length, 0);
  const job: LabelJob = {
    id: 'lb_video_1',
    name: 'dashcam-active',
    classes: ['bolt', 'nut'],
    instructions: 'Check hard video frames.',
    created: new Date().toISOString(),
    status: 'idle',
    counts: { images: images.length, pending: 0, labeled: images.length, failed: 0, boxes: boxesCount },
    run: null,
    usage: { calls: 0, input_tokens: 0, cached_input_tokens: 0, output_tokens: 0, cost_usd: null },
    dataset_id: null,
  };
  return { job, images };
}

function wireVideoJob(fixture: { job: LabelJob; images: LabelImage[] }) {
  const store = fixture.images.map((i) => ({ ...i, boxes: i.boxes.map((b) => ({ ...b })) }));
  vi.spyOn(env.api, 'labelJob').mockImplementation(async () => ({
    ...fixture.job,
    counts: {
      images: store.length,
      pending: store.filter((i) => i.status === 'pending').length,
      labeled: store.filter((i) => i.status === 'labeled').length,
      failed: store.filter((i) => i.status === 'failed').length,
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
    const found = store.find((i) => i.id === imageId)!;
    found.reviewed = reviewed;
    return { ...found };
  });
  const updateSpy = vi.spyOn(env.api, 'updateLabelImage').mockImplementation(async (_jobId, imageId, boxes) => {
    const found = store.find((i) => i.id === imageId)!;
    found.boxes = boxes;
    found.status = 'labeled';
    found.source = 'manual';
    found.reviewed = true;
    return { ...found };
  });
  return { store, reviewSpy, updateSpy };
}

describe('Provenance helpers, badge, and inspector panel', () => {
  it('formats timestamps, selection reasons, split hints, and detects video provenance', () => {
    expect([
      formatTimestampMs(0),
      formatTimestampMs(-50),
      formatTimestampMs(Number.NaN),
      formatTimestampMs(1_240),
      formatTimestampMs(59_960),
      formatTimestampMs(65_400),
      formatTimestampMs(3_661_500),
    ]).toEqual(['00:00.0', '00:00.0', '00:00.0', '00:01.2', '01:00.0', '01:05.4', '01:01:01.5']);

    expect([
      reasonLabel('uncertain'),
      reasonLabel('disappeared'),
      reasonLabel('disagreement'),
      reasonLabel('empty_frame'),
      reasonLabel('representative_holdout'),
      reasonLabel('motion_blur'),
      reasonLabel('low-iou_spike'),
      reasonLabel('   '),
    ]).toEqual(['Uncertain', 'Disappeared', 'Disagreement', 'Empty frame', 'Untouched test', 'Motion blur', 'Low iou spike', 'Selected']);

    expect([splitHintLabel('train'), splitHintLabel('val'), splitHintLabel('test')]).toEqual(['Train', 'Val', 'Untouched test']);

    expect(hasVideoProvenance([])).toBe(false);
    expect(hasVideoProvenance([makeLabelImage()])).toBe(false);
    expect(hasVideoProvenance([makeLabelImage(), makeLabelImage({ provenance: makeProv() })])).toBe(true);
  });

  it('renders ProvenanceBadge and ProvenancePanel with full metadata and proposal delta', () => {
    const prov = makeProv({
      clip: 'yard-cam-04.mp4',
      timestamp_ms: 125_300,
      frame_index: 3759,
      model_id: 'm_yard_s',
      model_name: 'yard-folo-s',
      compare_model_id: 'm_yard_n',
      compare_model_name: 'yard-folo-n',
      reasons: ['uncertain', 'disagreement', 'custom_glare'],
      detail: 'Disagreement at IoU 0.18 with glare on windshield.',
      score: 0.92,
      proposed_boxes: 3,
      split_hint: 'test',
    });

    env.mount(() => <ProvenanceBadge provenance={prov} density="m" />);
    const badge = q('[data-provenance-badge]', env.target);
    expect(badge.textContent).toContain('yard-cam-04.mp4');
    expect(badge.textContent).toContain('02:05.3');
    expect(badge.textContent).toContain('Untouched test');
    expect(badge.textContent).toContain('Uncertain');
    expect(badge.textContent).toContain('Disagreement');
    expect(badge.textContent).toContain('+1');

    env.mount(() => <ProvenanceBadge provenance={makeProv({ reasons: ['representative_holdout'], split_hint: 'test' })} density="m" />);
    expect(qa('.pchip', env.target).map((c) => c.textContent?.trim())).toEqual(['Untouched test']);

    env.mount(() => <ProvenancePanel provenance={prov} boxCount={2} />);
    const panel = q('[data-provenance-panel]', env.target);
    expect(panel.textContent).toContain('yard-cam-04.mp4');
    expect(panel.textContent).toContain('02:05.3');
    expect(panel.textContent).toContain('frame 3,759');
    expect(panel.textContent).toContain('yard-folo-s');
    expect(panel.textContent).toContain('yard-folo-n');
    expect(panel.textContent).toContain('Uncertain');
    expect(panel.textContent).toContain('Disagreement');
    expect(panel.textContent).toContain('Custom glare');
    expect(panel.textContent).toContain('Disagreement at IoU 0.18 with glare on windshield.');
    expect(panel.textContent).toContain('0.92');
    expect(panel.textContent).toContain('Untouched test');
    expect(q('[data-proposal-count]', panel).textContent).toBe('3 boxes proposed → 2 current');
  });
});

describe('LabelJob gallery provenance filters and tiles', () => {
  it('omits video reason/split controls on classic non-video jobs', async () => {
    await openJobPage(env, '/datasets/label/lb_51d0');
    expect(selectByAria('Filter images by class', env.target)).not.toBeNull();
    expect(selectByAria('Filter images by clip', env.target)).toBeNull();
    expect(selectByAria('Filter images by selection reason', env.target)).toBeNull();
    expect(selectByAria('Filter images by split role', env.target)).toBeNull();
    expect(env.target.querySelector('[data-provenance-badge]')).toBeNull();
    expect(env.target.querySelector('[data-confirm-empty]')).toBeNull();
  });

  it('filters provenance jobs by reason and split role, shows confirm-empty tile mark, and clears filters', async () => {
    const fixture = makeVideoJobFixture(false);
    wireVideoJob(fixture);

    // Verify LabelTile renders ProvenanceBadge and confirm-empty indicator on unreviewed empty model proposals.
    env.mount(() => <LabelTile img={fixture.images[1]!} jobId={fixture.job.id} classes={fixture.job.classes} boxes density="m" />);
    expect(q('[data-confirm-empty]', env.target).textContent).toBe('0 boxes · confirm empty');
    expect(q('[data-provenance-badge]', env.target).textContent).toContain('dashcam-01.mp4');
    expect(q('[data-provenance-badge]', env.target).textContent).toContain('00:45.5');

    await openJobPage(env, `/datasets/label/${fixture.job.id}`);
    const reasonSel = selectByAria('Filter images by selection reason', env.target);
    const splitSel = selectByAria('Filter images by split role', env.target);
    expect(reasonSel).not.toBeNull();
    expect(splitSel).not.toBeNull();
    expect([...reasonSel!.options].map((o) => o.textContent)).toEqual([
      'All reasons', 'Uncertain', 'Disappeared', 'Disagreement', 'Empty frame', 'Untouched test',
    ]);
    expect([...splitSel!.options].map((o) => o.textContent)).toEqual([
      'All splits', 'Train', 'Val', 'Untouched test',
    ]);
    const clipSel = env.target.querySelector<HTMLSelectElement>('select[aria-label="Filter images by clip"]');
    expect(clipSel).not.toBeNull();
    expect([...clipSel!.options].map((o) => o.textContent)).toEqual([
      'All clips', 'dashcam-01.mp4', 'dashcam-02.mp4', 'holdout-03.mp4',
    ]);

    const statusAll = () => qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]', env.target)
      .find((b) => b.textContent?.startsWith('All'))?.textContent;
    expect(statusAll()).toBe('All4');

    setSelect(clipSel!, 'dashcam-01.mp4');
    expect(router.route.query.get('clip')).toBe('dashcam-01.mp4');
    expect(statusAll()).toBe('All2');
    setSelect(clipSel!, '');
    expect(router.route.query.has('clip')).toBe(false);
    expect(statusAll()).toBe('All4');

    // ?show=unreviewed aliases ?show=review (labeled unreviewed frames only).
    router.go(`/datasets/label/${fixture.job.id}?show=unreviewed`, { replace: true });
    flushSync();
    const reviewTab = qa<HTMLButtonElement>('[aria-label="Filter images by status"] [role="radio"]', env.target)
      .find((b) => b.textContent?.startsWith('To review'))!;
    expect(reviewTab.getAttribute('aria-checked')).toBe('true');
    router.go(`/datasets/label/${fixture.job.id}`, { replace: true });
    flushSync();

    setSelect(reasonSel!, 'uncertain');
    expect(router.route.query.get('reason')).toBe('uncertain');
    expect(statusAll()).toBe('All2');

    setSelect(splitSel!, 'val');
    expect(router.route.query.get('split')).toBe('val');
    expect(statusAll()).toBe('All1');

    // Opening the editor while filtered steps only through the filtered match (v3).
    router.go(`/datasets/label/${fixture.job.id}?reason=uncertain&split=val&image=v3`, { replace: true });
    flushSync();
    await until(() => editor()?.open && editor()?.querySelector('.ed'), 'filtered editor open');
    expect(q('.pos', editor()!).textContent?.trim()).toBe('1 of 1');
    expect([byAria('Previous image').disabled, byAria('Next image').disabled]).toEqual([true, true]);
    click(byAria('Close'));
    await until(() => !editor()?.open, 'filtered editor closed');

    // Empty intersection -> clear all filters restores everything.
    setSelect(splitSel!, 'test');
    await until(() => button('Show all', env.target), 'empty filter');
    expect(text(env.target)).toMatch(/Uncertain.*Untouched test/);
    click(button('Show all', env.target));
    await until(() => !router.route.query.has('reason') && !router.route.query.has('split'), 'filters cleared');
    expect(statusAll()).toBe('All4');
  });
});

describe('Editor provenance inspection and model-proposal review', () => {
  it('shows ProvenancePanel, confirms empty model frames, approves proposals, and saves missed boxes', async () => {
    const fixture = makeVideoJobFixture(false);
    const { store, reviewSpy, updateSpy } = wireVideoJob(fixture);

    // 1. Open unreviewed non-empty model proposal (v1) -> Approve proposals + live proposal count.
    await openEditor(env, 'v1', fixture.job.id);
    expect(q('[data-provenance-panel]', editor()!).textContent).toContain('dashcam-01.mp4');
    expect(q('[data-provenance-panel]', editor()!).textContent).toContain('folo-n');
    expect(q('[data-proposal-count]', editor()!).textContent).toBe('1 box proposed · 1 current');
    expect(inEditor('Approve proposals')).toBeDefined();
    expect(inEditor('Looks right')).toBeUndefined();
    expect(footer()).toContain('Proposals right?');

    click(inEditor('Approve proposals'));
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v1', true, expect.any(String)));
    expect(store.find((i) => i.id === 'v1')).toMatchObject({ reviewed: true, source: 'model' });
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v2'));
    await loadEditorImage();

    // 2. Now on unreviewed empty model proposal (v2) -> Confirm empty frame.
    expect(q('[data-proposal-count]', editor()!).textContent).toBe('0 boxes proposed · 0 current');
    expect(inEditor('Confirm empty frame')).toBeDefined();
    expect(footer()).toContain('No boxes proposed.');

    // Adding a missed box switches from Confirm empty frame to Save; discarding brings Confirm empty frame back.
    addBox();
    expect(q('[data-proposal-count]', editor()!).textContent).toBe('0 boxes proposed → 1 current');
    expect(inEditor('Save')).toBeDefined();
    expect(inEditor('Confirm empty frame')).toBeUndefined();
    click(inEditor('Discard'));
    expect(inEditor('Confirm empty frame')).toBeDefined();

    // Confirm empty frame marks reviewed: true with boxes: [] and advances to v3.
    click(inEditor('Confirm empty frame'));
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v2', true, expect.any(String)));
    expect(store.find((i) => i.id === 'v2')).toMatchObject({ reviewed: true, source: 'model', boxes: [] });
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v3'));
    await loadEditorImage();

    // 3. Draw/add a missed box on v3 and save -> saves source: 'manual', reviewed: true.
    addBox();
    click(inEditor('Save'));
    await vi.waitFor(() => expect(updateSpy).toHaveBeenCalledWith(fixture.job.id, 'v3', expect.any(Array), expect.any(String)));
    expect(store.find((i) => i.id === 'v3')).toMatchObject({ reviewed: true, source: 'manual' });
    expect(store.find((i) => i.id === 'v3')!.boxes).toHaveLength(2);

    // 4. Keyboard Enter on v4 approves proposal cleanly.
    pressKey('j');
    await vi.waitFor(() => expect(router.route.query.get('image')).toBe('v4'));
    await loadEditorImage();
    expect(q('[data-provenance-panel]', editor()!).textContent).toContain('Untouched test');
    expect(pressKey('Enter').defaultPrevented).toBe(true);
    await vi.waitFor(() => expect(reviewSpy).toHaveBeenCalledWith(fixture.job.id, 'v4', true, expect.any(String)));
  });

  it('omits ProvenancePanel on classic non-video images', async () => {
    await openEditor(env, '23', 'lb_51d0');
    expect(editor()!.querySelector('[data-provenance-panel]')).toBeNull();
    expect(inEditor('Looks right')).toBeDefined();
  });
});

describe('DatasetDialog leakage-safe options and live preview', () => {
  const submitBtn = () => q<HTMLButtonElement>('dialog[open] button[type="submit"]');
  const switchByLabel = (label: string) => {
    const lbl = qa('dialog[open] label.switch').find((el) => el.textContent?.includes(label));
    return lbl?.querySelector<HTMLInputElement>('input[type="checkbox"]') ?? null;
  };

  it('defaults video jobs to reviewed_only + temporal_blocks, shows live preview, blocks 0-train export, and exports configured request', async () => {
    const fixture = makeVideoJobFixture(false);
    const zeroPreview: LabelSplitSummary = {
      strategy: 'temporal_blocks',
      reviewed_only: true,
      total_images: 4,
      eligible_images: 0,
      train_images: 0,
      val_images: 0,
      test_images: 0,
      excluded_unreviewed: 4,
      excluded_unlabeled: 0,
      excluded_guard_gap: 0,
      excluded_near_duplicates: 0,
      guard_gap_s: 15,
      dedup_dhash_distance: 6,
      min_cross_split_gap_s: null,
      min_cross_split_dhash_distance: null,
      warnings: [
        'Excluded 4 unreviewed images because reviewed_only is enabled.',
        'No training images remain after filtering; review more frames or adjust split settings before exporting.',
      ],
    };
    const readyPreview: LabelSplitSummary = {
      strategy: 'temporal_blocks',
      reviewed_only: true,
      total_images: 6,
      eligible_images: 5,
      train_images: 2,
      val_images: 1,
      test_images: 1,
      excluded_unreviewed: 0,
      excluded_unlabeled: 1,
      excluded_guard_gap: 1,
      excluded_near_duplicates: 1,
      guard_gap_s: 15,
      dedup_dhash_distance: 6,
      train_clips: ['dashcam-01.mp4'],
      val_clips: ['dashcam-02.mp4'],
      test_clips: ['holdout-03.mp4'],
      min_cross_split_gap_s: 18.5,
      min_cross_split_dhash_distance: 11,
      warnings: ['Excluded 1 near-duplicate image (protecting reserved test first).'],
    };

    const previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(zeroPreview);
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset').mockResolvedValue({
      id: 'ds_video_1', name: 'dashcam-active', path: '/data/ds_video_1', format: 'yolo',
      classes: fixture.job.classes, created: new Date().toISOString(), splits: { train: 2, val: 1, test: 1 },
    } satisfies Dataset);
    const oncreated = vi.fn();

    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated });
    expect(undescribedFields(document)).toEqual([]);

    // Video job defaults: reviewed_only = true, split_strategy = temporal_blocks, temporal options shown.
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(true);
    expect(q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent).toBe('Temporal blocks');
    expect(document.querySelector('[data-temporal-options]')).not.toBeNull();
    expect(switchByLabel('Local motion check')?.checked).toBe(true);

    // Distinct clips populated and mutually exclusive across Val and Untouched test.
    const valClipBtn = q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]');
    const testClipSame = q<HTMLButtonElement>('[data-test-clip="dashcam-02.mp4"]');
    const testClipOther = q<HTMLButtonElement>('[data-test-clip="holdout-03.mp4"]');
    expect(testClipSame.disabled).toBe(false);
    click(valClipBtn);
    expect([valClipBtn.getAttribute('aria-pressed'), testClipSame.disabled]).toEqual(['true', true]);
    click(testClipOther);
    expect([testClipOther.getAttribute('aria-pressed'), q<HTMLButtonElement>('[data-val-clip="holdout-03.mp4"]').disabled]).toEqual(['true', true]);

    // Live preview called with temporal settings and clip overrides; 0 train disables export with clear reason.
    await until(() => q('[data-preview-warnings]').textContent?.includes('Excluded 4 unreviewed'), 'zero-train preview');
    expect(q('[data-preview-train]').textContent).toContain('0');
    expect(q('[data-preview-exclusions]').textContent).toContain('4 unreviewed');
    expect(submitBtn().disabled).toBe(true);
    expect(text(q('dialog[open] footer'))).toMatch(/No reviewed training images/);
    submitForm();
    await settle();
    expect(createSpy).not.toHaveBeenCalled();

    // Now simulate reviewed images ready -> live preview updates counts, exclusions, audit metrics, and warnings.
    env.resetSubcase();
    const reviewedFixture = makeVideoJobFixture(true);
    const pSpy2 = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue(readyPreview);
    const cSpy2 = vi.spyOn(hub.api, 'createLabelDataset').mockResolvedValue({
      id: 'ds_video_2', name: 'dashcam-active', path: '/data/ds_video_2', format: 'yolo',
      classes: reviewedFixture.job.classes, created: new Date().toISOString(), splits: { train: 2, val: 1, test: 1 },
    } satisfies Dataset);
    const oncreated2 = vi.fn();

    env.open(DatasetDialog, { open: true, job: reviewedFixture.job, images: reviewedFixture.images, oncreated: oncreated2 });
    await until(() => q('[data-preview-audit]').textContent?.includes('18.5s gap'), 'ready preview');
    expect([
      q('[data-preview-train]').textContent,
      q('[data-preview-val]').textContent,
      q('[data-preview-test]').textContent,
      q('[data-preview-exclusions]').textContent,
      q('[data-min-dhash]').textContent,
      q('[data-preview-warnings]').textContent,
      submitBtn().disabled,
    ]).toEqual([
      expect.stringContaining('2'),
      expect.stringContaining('1'),
      expect.stringContaining('1'),
      expect.stringMatching(/1 unlabeled.*1 guard gap.*1 near-duplicates/),
      'dHash 11 bits',
      expect.stringContaining('near-duplicate'),
      false,
    ]);

    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]'));
    click(q<HTMLButtonElement>('[data-test-clip="holdout-03.mp4"]'));
    await until(() => pSpy2.mock.calls.some(([, req]) => req.test_clips?.includes('holdout-03.mp4')), 'preview with clips');

    submitForm();
    await vi.waitFor(() => expect(oncreated2).toHaveBeenCalled());
    expect(cSpy2).toHaveBeenCalledWith(reviewedFixture.job.id, {
      name: 'dashcam-active',
      val_fraction: 0.2,
      reviewed_only: true,
      split_strategy: 'temporal_blocks',
      guard_gap_s: 15,
      dedup_dhash_distance: 6,
      dedup_local_luma: true,
      val_clips: ['dashcam-02.mp4'],
      test_clips: ['holdout-03.mp4'],
    });
    expect(previewSpy.mock.calls.length).toBeGreaterThan(0);
  });

  it('aborts stale preview requests and sends null when guard gap or dHash inputs are cleared', async () => {
    const fixture = makeVideoJobFixture(true);
    const firstGate = deferred<LabelSplitSummary>();
    const signals: AbortSignal[] = [];
    const previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req, signal) => {
      if (signal) signals.push(signal);
      if (signals.length === 1) return firstGate.promise;
      return Promise.resolve({
        strategy: req.split_strategy ?? 'temporal_blocks',
        reviewed_only: !!req.reviewed_only,
        total_images: 4,
        eligible_images: 4,
        train_images: 3,
        val_images: 1,
        test_images: 0,
        excluded_unreviewed: 0,
        excluded_unlabeled: 0,
        excluded_guard_gap: 0,
        excluded_near_duplicates: 0,
        guard_gap_s: req.guard_gap_s ?? null,
        dedup_dhash_distance: req.dedup_dhash_distance ?? null,
      });
    });

    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated: noop });
    expect(signals).toHaveLength(1);
    expect(signals[0]!.aborted).toBe(false);

    // Toggling Reviewed truth only aborts the first preview request immediately.
    click(switchByLabel('Reviewed truth only')!);
    expect(signals[0]!.aborted).toBe(true);
    await until(() => q('[data-preview-train]').textContent?.includes('3'), 'second preview landed');

    // Resolving the stale first response must NOT overwrite the newer preview.
    firstGate.resolve({
      strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 0,
      train_images: 0, val_images: 0, test_images: 0,
      excluded_unreviewed: 4, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
    });
    await settle();
    expect(q('[data-preview-train]').textContent).toContain('3');

    // Clearing Guard gap (s) and Perceptual dedup distance sends nulls after debounce.
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-gap"]'), '');
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-dedup"]'), '');
    await until(() => previewSpy.mock.calls.some(([, req]) => req.guard_gap_s === null && req.dedup_dhash_distance === null), 'cleared numeric preview');
  });

  it('preserves classic non-video defaults and minimal export payload', async () => {
    const job = await hub.api.labelJob('lb_51d0');
    const images = (await hub.api.labelImages('lb_51d0', { limit: 50 })).images;
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset');
    const oncreated = vi.fn();

    env.open(DatasetDialog, { open: true, job, images, oncreated });
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(false);
    expect(q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent).toBe('Random');
    expect(document.querySelector('[data-temporal-options]')).toBeNull();
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'classic preview');

    submitForm();
    await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
    expect(createSpy).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: 0.2 });

    // Classic Random export arms refuse_discarding_test_holdout on servers advertising label_random_holdout_guard
    // so a concurrently uploaded first reserved test frame is atomically rejected before SSE updates the dialog.
    env.resetSubcase();
    const guardSys = await hub.api.system();
    const guardedCreateSpy = vi.spyOn(hub.api, 'createLabelDataset');
    const guardedDone = vi.fn();
    // Upload a reserved test frame directly to the mock job AFTER capturing the stale plain `images` list.
    const lateBmp = encodeRgbaToBmp24(new Uint8Array([10, 20, 30, 255]), 1, 1);
    const addedLate = await hub.api.addLabelImages(
      'lb_51d0',
      [new File([lateBmp], 'late_holdout.bmp', { type: 'image/bmp' })],
      undefined,
      [{ file: 'late_holdout.bmp', provenance: { clip: 'late.mp4', split_hint: 'test' } }],
    );
    expect(addedLate.added).toHaveLength(1);
    env.open(DatasetDialog, { open: true, job, images, system: guardSys, oncreated: guardedDone });
    await until(() => q('[data-preview-train]').textContent?.includes('29'), 'guarded classic preview');
    submitForm();
    await until(() => q('dialog[open] [role="alert"]')?.textContent?.match(/reserved untouched test/i), 'atomic server rejection on stale classic dialog');
    expect(guardedCreateSpy).toHaveBeenCalledWith(
      'lb_51d0',
      expect.objectContaining({ val_fraction: 0.2, refuse_discarding_test_holdout: true }),
    );
    expect(guardedDone).not.toHaveBeenCalled();

    // Non-video job with model proposals defaults to reviewed_only: true + Random split.
    env.resetSubcase();
    const modelOnlyImages = [makeLabelImage({ id: 'm1', status: 'labeled', source: 'model', reviewed: false })];
    env.open(DatasetDialog, { open: true, job, images: modelOnlyImages, oncreated: noop });
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(true);
    expect(q('dialog[open] [aria-label="Split strategy"] [aria-checked="true"]').textContent).toBe('Random');
    expect(document.querySelector('[data-temporal-options]')).toBeNull();
  });

  it('gates Create when reviewed_only + temporal_blocks warns of unreviewed reserved test frames and unblocks on Random', async () => {
    const fixture = makeVideoJobFixture(true);
    // Mark only the reserved test frame unreviewed while train/val stay reviewed.
    const mixedImages = fixture.images.map((im) =>
      im.provenance?.split_hint === 'test' ? { ...im, reviewed: false } : im,
    );
    const previewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req) => Promise.resolve({
      strategy: req.split_strategy ?? 'temporal_blocks',
      reviewed_only: !!req.reviewed_only,
      total_images: 4,
      eligible_images: 3,
      train_images: 2,
      val_images: 1,
      test_images: 0,
      excluded_unreviewed: req.reviewed_only ? 1 : 0,
      excluded_unlabeled: 0,
      excluded_guard_gap: 0,
      excluded_near_duplicates: 0,
      ...(req.reviewed_only && req.split_strategy === 'temporal_blocks'
        ? { warnings: ['1 reserved untouched test frame(s) are still unreviewed (holdout.jpg); review or remove them before exporting with reviewed_only so cross-split deduplication and guard gaps protect the test holdout.'] }
        : {}),
    }));
    const createSpy = vi.spyOn(hub.api, 'createLabelDataset');

    env.open(DatasetDialog, { open: true, job: fixture.job, images: mixedImages, oncreated: noop });
    await until(() => q('[data-preview-warnings]').textContent?.includes('reserved untouched test frame'), 'reserved test warning');
    const createBtn = () => q<HTMLButtonElement>('dialog[open] footer button[type="submit"]');
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/reserved untouched test frame/i);

    // Switching to Random split STILL gates Create until the user explicitly confirms retiring the reserved test holdout.
    const randRadio = [...document.querySelectorAll<HTMLButtonElement>('dialog[open] [aria-label="Split strategy"] [role="radio"]')]
      .find((b) => b.textContent?.trim() === 'Random')!;
    const tempRadio = [...document.querySelectorAll<HTMLButtonElement>('dialog[open] [aria-label="Split strategy"] [role="radio"]')]
      .find((b) => b.textContent?.trim() === 'Temporal blocks')!;
    click(randRadio);
    await until(() => previewSpy.mock.calls.some(([, r]) => r.split_strategy === 'random'), 'random preview requested');
    expect(document.querySelector('[data-random-holdout-warning]')?.textContent).toMatch(/1 reserved untouched test frame/i);
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/Confirm retiring the untouched test holdout/i);
    expect(createSpy).not.toHaveBeenCalled();

    // Flipping the explicit retirement switch unlocks Create; switching back to Temporal blocks resets consent.
    // On a server advertising label_random_holdout_guard, Random preview arms refuse_discarding_test_holdout before opt-in and omits it after opt-in.
    const prevFeats = hub.features;
    hub.features = ['agent_labeling', 'label_provenance', 'label_video_splits', 'label_random_holdout_guard'];
    try {
      const retireSwitch = () => switchByLabel('Retire untouched test holdout and export with Random split')!;
      click(tempRadio);
      click(randRadio);
      await until(() => previewSpy.mock.calls.some(([, r]) => r.split_strategy === 'random' && r.refuse_discarding_test_holdout === true), 'arms refuse_discarding_test_holdout before opt-in');
      click(retireSwitch());
      await until(() => !createBtn().disabled && previewSpy.mock.calls.at(-1)?.[1]?.refuse_discarding_test_holdout !== true, 'explicit holdout retirement unlocks create and omits guard');
      click(tempRadio);
      click(randRadio);
      await until(() => createBtn().disabled && !retireSwitch().checked, 'switching strategy resets holdout consent');
      expect(createSpy).not.toHaveBeenCalled();
    } finally {
      hub.features = prevFeats;
    }

    // A video job with 0 reserved test frames still requires explicit opt-in before switching to Random.
    env.resetSubcase();
    const noTestImages = fixture.images.filter((im) => im.provenance?.split_hint !== 'test');
    vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue({
      strategy: 'random', reviewed_only: true, total_images: 3, eligible_images: 3,
      train_images: 2, val_images: 1, test_images: 0,
      excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
    });
    env.open(DatasetDialog, { open: true, job: fixture.job, images: noTestImages, oncreated: noop });
    await until(() => !createBtn().disabled, 'initial temporal preview');
    const randRadio2 = [...document.querySelectorAll<HTMLButtonElement>('dialog[open] [aria-label="Split strategy"] [role="radio"]')]
      .find((b) => b.textContent?.trim() === 'Random')!;
    click(randRadio2);
    await until(() => !!document.querySelector('[data-random-holdout-warning]'), 'video random warns');
    expect(document.querySelector('[data-random-holdout-warning]')?.textContent).toMatch(/clip boundaries/i);
    expect(createBtn().disabled).toBe(true);
    click(switchByLabel('Retire untouched test holdout and export with Random split')!);
    await until(() => !createBtn().disabled, 'opt-in unlocks random');

    // Initial image load blocks preview and Create until imagesLoading clears, then applies safe video defaults.
    env.resetSubcase();
    const loadingPreviewSpy = vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue({
      strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4,
      train_images: 2, val_images: 1, test_images: 1,
      excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
    });
    const loadProps = deep<DatasetDialogProps>({ open: true, job: fixture.job, images: [], imagesLoading: true, oncreated: noop });
    env.open(DatasetDialog, loadProps);
    flushSync();
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/Loading job images/i);
    expect(loadingPreviewSpy).not.toHaveBeenCalled();
    loadProps.images = fixture.images;
    loadProps.imagesLoading = false;
    flushSync();
    await until(() => loadingPreviewSpy.mock.calls.length === 1 && !createBtn().disabled, 'loaded video defaults');
    expect(loadingPreviewSpy.mock.calls[0]?.[1]).toMatchObject({ reviewed_only: true, split_strategy: 'temporal_blocks' });

    // Legacy 404/501 preview fallback still blocks export when a reviewed reserved test frame or video provenance is known.
    env.resetSubcase();
    vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValue(new ApiError(404, 'not_found', 'legacy'));
    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated: noop });
    await until(() => q('dialog[open] footer .why').textContent?.includes('reserved untouched test frames'), 'legacy reserved test block');
    expect(createBtn().disabled).toBe(true);

    env.resetSubcase();
    vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValue(new ApiError(404, 'not_found', 'legacy'));
    env.open(DatasetDialog, { open: true, job: fixture.job, images: noTestImages, oncreated: noop });
    await until(() => q('dialog[open] footer .why').textContent?.includes('cannot enforce temporal splits for video jobs'), 'legacy video job block');
    expect(createBtn().disabled).toBe(true);

    // Informational override warning mentioning a clip named `reserved untouched test frames.mp4` must NOT false-trigger the holdout gate!
    env.resetSubcase();
    vi.spyOn(hub.api, 'previewLabelDataset').mockResolvedValue({
      strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4,
      train_images: 3, val_images: 1, test_images: 0,
      excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
      warnings: ["Explicit val_clips moved clip 'reserved untouched test frames.mp4' from test hint into val."],
    });
    env.open(DatasetDialog, { open: true, job: fixture.job, images: fixture.images, oncreated: noop });
    await until(() => q('[data-preview-train]').textContent?.includes('3'), 'override preview');
    expect(createBtn().disabled).toBe(false);
  });

  it('handles legacy servers without label_video_splits, mid-open proposal arrival, stale/error preview gating, clip pruning, and bad numeric input', async () => {
    const createBtn = () => q<HTMLButtonElement>('dialog[open] footer button[type="submit"]');
    const job = await hub.api.labelJob('lb_51d0');
    const plainImages = (await hub.api.labelImages('lb_51d0', { limit: 10 })).images;

    // 1. Legacy server (`hub.features` lacks `label_video_splits`): hides unsupported safeguard controls and sends minimal payload.
    const prevFeatures = hub.features;
    hub.features = ['label'];
    try {
      const pSpy = vi.spyOn(hub.api, 'previewLabelDataset');
      const cSpy = vi.spyOn(hub.api, 'createLabelDataset');
      const oncreated = vi.fn();
      env.open(DatasetDialog, { open: true, job, images: plainImages, oncreated });
      expect(switchByLabel('Reviewed truth only')).toBeNull();
      expect(document.querySelector('[data-preview-legacy]')).not.toBeNull();
      expect(pSpy).not.toHaveBeenCalled();
      expect(createBtn().disabled).toBe(false);
      submitForm();
      await vi.waitFor(() => expect(oncreated).toHaveBeenCalled());
      expect(cSpy).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: 0.2 });

      // On a legacy server with unreviewed model proposals, Create is blocked so proposals cannot silently enter training.
      env.resetSubcase();
      hub.features = ['label'];
      const unrevModel = [makeLabelImage({ id: 'm_unrev', status: 'labeled', source: 'model', reviewed: false })];
      env.open(DatasetDialog, { open: true, job, images: unrevModel, oncreated: noop });
      expect(createBtn().disabled).toBe(true);
      expect(q('dialog[open] footer .why').textContent).toMatch(/cannot enforce Reviewed truth only/i);
    } finally {
      hub.features = prevFeatures;
    }

    // 2. 404 preview fallback stays sticky across validation-share changes (no extra 404 or control flicker) and allows classic export.
    env.resetSubcase();
    const p404 = vi.spyOn(hub.api, 'previewLabelDataset').mockRejectedValue(new ApiError(404, 'not_found', 'no preview'));
    const c404 = vi.spyOn(hub.api, 'createLabelDataset');
    const done404 = vi.fn();
    env.open(DatasetDialog, { open: true, job, images: plainImages, oncreated: done404 });
    await until(() => !!document.querySelector('[data-preview-legacy]'), '404 legacy fallback');
    expect(switchByLabel('Reviewed truth only')).toBeNull();
    click(q<HTMLButtonElement>('dialog[open] [aria-label="Validation share"] [role="radio"]:not([aria-checked="true"])'));
    await settle();
    expect(p404).toHaveBeenCalledTimes(1);
    expect(switchByLabel('Reviewed truth only')).toBeNull();
    expect(createBtn().disabled).toBe(false);
    submitForm();
    await vi.waitFor(() => expect(done404).toHaveBeenCalled());
    expect(c404).toHaveBeenCalledWith('lb_51d0', { name: 'fasteners-review', val_fraction: expect.any(Number) });

    // 3. Mid-open proposal arrival flips `reviewedOnly` to true unless the user explicitly opted out.
    env.resetSubcase();
    const openProps = deep<DatasetDialogProps>({ open: true, job, images: plainImages, oncreated: noop });
    env.open(DatasetDialog, openProps);
    await until(() => !createBtn().disabled, 'classic ready');
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(false);
    openProps.images = [...plainImages, makeLabelImage({ id: 'late_prop', status: 'labeled', source: 'model', reviewed: false })];
    flushSync();
    expect(switchByLabel('Reviewed truth only')?.checked).toBe(true);

    // 4. Non-404 preview error clears stale zero-train summary, gates Create cleanly, and Retry recovers.
    env.resetSubcase();
    const vid = makeVideoJobFixture(false);
    let call = 0;
    vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req) => {
      call++;
      if (call === 1) {
        return Promise.resolve({
          strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 0,
          train_images: 0, val_images: 0, test_images: 0,
          excluded_unreviewed: 4, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
        });
      }
      if (call === 2) return Promise.reject(new ApiError(503, 'unavailable', 'temporary backend hiccup'));
      return Promise.resolve({
        strategy: req.split_strategy ?? 'temporal_blocks', reviewed_only: !!req.reviewed_only, total_images: 4, eligible_images: 4,
        train_images: 3, val_images: 1, test_images: 0,
        excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
      });
    });
    env.open(DatasetDialog, { open: true, job: vid.job, images: vid.images, oncreated: noop });
    await until(() => q('dialog[open] footer .why').textContent?.includes('No reviewed training images'), 'initial zero-train');
    click(switchByLabel('Reviewed truth only')!);
    await until(() => !!document.querySelector('[data-preview-error]'), 'transient preview error');
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/Split preview failed/i);
    expect(q('dialog[open] footer .why').textContent).not.toMatch(/No reviewed training images/i);
    click(q<HTMLButtonElement>('[data-preview-retry]'));
    await until(() => !createBtn().disabled && q('[data-preview-train]').textContent?.includes('3'), 'retry recovered');

    // 5. Pending preview gates Create while settings change; invalid numeric input gates Create; removed clip is pruned from request.
    env.resetSubcase();
    const revVid = makeVideoJobFixture(true);
    const gate = deferred<LabelSplitSummary>();
    let nCalls = 0;
    const reqs: LabelDatasetRequest[] = [];
    vi.spyOn(hub.api, 'previewLabelDataset').mockImplementation((_id, req) => {
      reqs.push(req);
      nCalls++;
      if (nCalls === 2) return gate.promise;
      return Promise.resolve({
        strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4,
        train_images: 2, val_images: 1, test_images: 1,
        excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
      });
    });
    const clipProps = deep<DatasetDialogProps>({ open: true, job: revVid.job, images: revVid.images, oncreated: noop });
    env.open(DatasetDialog, clipProps);
    await until(() => !createBtn().disabled, 'initial valid preview');
    click(q<HTMLButtonElement>('[data-val-clip="dashcam-02.mp4"]'));
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/Checking split preview/i);
    gate.resolve({
      strategy: 'temporal_blocks', reviewed_only: true, total_images: 4, eligible_images: 4,
      train_images: 2, val_images: 1, test_images: 1,
      excluded_unreviewed: 0, excluded_unlabeled: 0, excluded_guard_gap: 0, excluded_near_duplicates: 0,
    });
    await until(() => !createBtn().disabled, 'clip preview settled');
    // Removing every image of `dashcam-02.mp4` via SSE prunes it from `val_clips` on subsequent requests.
    clipProps.images = revVid.images
      .filter((im) => im.provenance?.clip !== 'dashcam-02.mp4')
      .map((im, idx) => (idx === 0 ? { ...im, reviewed: false } : im));
    flushSync();
    await until(() => reqs.length >= 3, 'pruned clip preview');
    expect(reqs.at(-1)?.val_clips).toBeUndefined();

    // True same-reviewed-count SSE swap (idx 0 flips false->true while test flips true->false; total reviewed stays 2).
    const beforeSwapCalls = reqs.length;
    clipProps.images = clipProps.images!.map((im, idx) =>
      idx === 0 ? { ...im, reviewed: true } : im.provenance?.split_hint === 'test' ? { ...im, reviewed: false } : im,
    );
    flushSync();
    await until(() => reqs.length > beforeSwapCalls, 'same-count review swap refreshes preview');

    // Out-of-range / non-integer numeric inputs show validation errors and disable Create.
    typeInput(q<HTMLInputElement>('dialog[open] input[id$="-dedup"]'), '1.5');
    expect(createBtn().disabled).toBe(true);
    expect(q('dialog[open] footer .why').textContent).toMatch(/Fix the split settings first/i);
  });
});
