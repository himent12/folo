// Step 3 of Video Active Learning: review gate, live leakage-safe split preview, reviewed export, confirmed fine-tune dialog, and run tracker.
import ArrowRight from '$icons/arrow-right';
import Database from '$icons/database';
import ExternalLink from '$icons/external-link';
import Play from '$icons/play';
import RefreshCw from '$icons/refresh-cw';
import Square from '$icons/square';
import Tags from '$icons/tags';
import { computed, createUniqueId, css, For } from 'fw';
import type { Device, LabelSplitStrategy } from '$lib/api/types';
import { count, eta, metric, num } from '$lib/format';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Stat from '$lib/ui/Stat';
import StatusBadge from '$lib/ui/StatusBadge';
import Switch from '$lib/ui/Switch';
import { Banner, ChoiceField, checkpointPicker, Fields, NumberField, resourceOptions, StepAction } from './Controls';
import { NONE_OPTION, RESERVED_TEST_WARN_RE } from './helpers';
import type { VideoWorkflowState } from './state';

const VAL_FRACTIONS: { value: '0.1' | '0.2' | '0.3'; label: string }[] = [{ value: '0.1', label: '10%' }, { value: '0.2', label: '20%' }, { value: '0.3', label: '30%' }];
const SPLIT_STRATEGIES: { value: LabelSplitStrategy; label: string }[] = [
  { value: 'temporal_blocks', label: 'Temporal blocks (leakage-safe)' },
  { value: 'random', label: 'Random' },
];

export default function FineTunePanel(props: { s: VideoWorkflowState }) {
  const s = props.s, uid = createUniqueId();
  const jobOptions = computed(() => [
    { value: NONE_OPTION, label: 'Select a labeling job…' },
    ...resourceOptions(s.labelJobs.data, (j) => `${num(j.counts.labeled)}/${num(j.counts.images)}`),
  ]);
  const checkpoint = checkpointPicker(s.models, s.startingRun);
  const deviceOptions = computed<{ value: Device; label: string }[]>(() => [
    { value: 'auto', label: 'Auto (best GPU or CPU)' },
    ...(s.system.data?.gpus ?? []).map((g) => ({ value: `gpu:${g.ordinal}` as Device, label: `gpu:${g.ordinal} · ${g.name}` })),
    { value: 'cpu', label: 'CPU' },
  ]);
  const reviewedCount = computed(() => (s.activeJob.get() ? Math.max(0, s.activeJob.get()!.counts.images - s.unreviewedTotal.get()) : 0));
  const isTemporal = computed(() => s.exportSplitStrategy.get() === 'temporal_blocks');
  const blockedByUnreviewedTest = computed(() =>
    s.exportReviewedOnly.get() && isTemporal.get()
    && (s.unreviewedTestImages.get().length > 0 || (s.splitPreview.get()?.warnings?.some((w) => RESERVED_TEST_WARN_RE.test(w)) ?? false)),
  );
  const exportGateReason = computed(() => {
    if (s.exporting.get()) return 'Exporting dataset…';
    if (!s.videoSplitsConfirmed.get()) return 'Confirming server video-labeling capabilities…';
    if (!s.activeJobId.get().trim()) return 'Select a labeling job first';
    if (s.jobLoading.get()) return 'Loading labeling job…';
    if (s.previewLoading.get()) return 'Checking split preview…';
    if (s.previewError.get()) return 'Split preview failed — refresh before exporting';
    if (s.blockedByRandomHoldout.get()) return 'Confirm retiring the untouched test holdout or switch back to Temporal blocks';
    if (blockedByUnreviewedTest.get()) {
      const n = s.unreviewedTestImages.get().length;
      return n > 0 ? `${count(n, 'reserved test frame')} still unreviewed — review in Labeling before exporting`
        : 'Reserved untouched test frames are still unreviewed — review in Labeling before exporting';
    }
    const prev = s.splitPreview.get();
    return !prev ? 'Checking split preview…' : prev.train_images <= 0 ? '0 training images are eligible for export' : null;
  });
  const fineTuneGateReason = computed(() =>
    s.startingRun.get() ? 'Starting run…'
      : !s.exportedDataset.get() ? 'Export a reviewed dataset first'
        : !s.fineTuneBaseModel.get() ? 'Select a base checkpoint model'
          : !s.fineTuneRunName.get().trim() ? 'Enter a run name'
            : null,
  );
  const runIsActive = computed(() => { const st = s.activeRun.get()?.status; return st === 'queued' || st === 'running' || st === 'stopping'; });

  return (
    <div class="ft-wrap" data-step-panel="finetune">
      <Panel
        title="1. Labeling review gate & split preview"
        actions={() => (
          <>
            {s.activeJobId.get() ? (
              <>
                <Button size="sm" variant="ghost" icon={RefreshCw} loading={s.jobLoading.get() || s.previewLoading.get()} onclick={() => s.refreshJobPreview()}>Refresh</Button>
                <Button size="sm" variant="secondary" iconRight={ExternalLink} href={href(`/datasets/label/${s.activeJobId.get()}?from=video`)}>Open in Labeling</Button>
              </>
            ) : null}
          </>
        )}
      >
        <div class="stack">
          <Field label="Labeling job" for={`${uid}-job`} hint="Attach the job uploaded in Step 2 or return from Labeling with ?job=<id>.">
            <Select id={`${uid}-job`} value={s.activeJobId.get() || NONE_OPTION} onchange={(v) => s.activeJobId.set(v === NONE_OPTION ? '' : v)} options={jobOptions.get()} />
          </Field>

          {!s.activeJobId.get() ? (
            <EmptyState icon={Tags} title="Choose a labeling job to inspect" description="Upload frames in Step 2 or pick an existing labeling job above to verify review coverage and leakage-safe splits." />
          ) : s.jobError.get() ? (
            <ErrorState error={s.jobError.get()} title="Could not load labeling job" retry={() => s.refreshJobPreview()} compact />
          ) : s.activeJob.get() ? (
            <>
              <KpiStrip label="Review gate counts">
                <Stat label="Total frames" value={num(s.activeJob.get()!.counts.images)} sub={`${num(s.activeJob.get()!.counts.labeled)} labeled`} />
                <Stat label="Reviewed" value={num(reviewedCount.get())} sub={`${num(s.unreviewedTotal.get())} unreviewed`} />
                <Stat label="Unreviewed test holdout" value={num(s.unreviewedTestImages.get().length)} sub={s.unreviewedTestImages.get().length > 0 ? 'Blocks export' : 'Ready'} />
                <Stat label="Boxes" value={num(s.activeJob.get()!.counts.boxes)} sub={count(s.activeJob.get()!.classes.length, 'class')} />
              </KpiStrip>

              {blockedByUnreviewedTest.get() ? (
                <Banner
                  tone="danger" data-unreviewed-test-gate=""
                  title={s.unreviewedTestImages.get().length > 0 ? `Export blocked: ${count(s.unreviewedTestImages.get().length, 'reserved untouched test frame')} still unreviewed` : 'Export blocked: reserved untouched test frames are still unreviewed'}
                  actions={() => <Button size="sm" variant="secondary" iconRight={ExternalLink} href={href(`/datasets/label/${s.activeJobId.get()}?from=video`)}>Review frames in Labeling</Button>}
                >
                  <p class="b-sub">
                    {s.unreviewedTestImages.get().length > 0 ? (
                      <>Review or remove reserved test holdout frames before exporting so cross-split deduplication and guard gaps protect the test split ({s.unreviewedTestImages.get().slice(0, 3).map((im) => im.file).join(', ')}{s.unreviewedTestImages.get().length > 3 ? ` +${s.unreviewedTestImages.get().length - 3} more` : ''}).</>
                    ) : <>Review or remove reserved test holdout frames in Labeling before exporting so cross-split deduplication and guard gaps protect the test split.</>}
                  </p>
                </Banner>
              ) : s.randomDiscardsHoldout.get() ? (
                <Banner
                  tone="danger" title="Random split discards the untouched test holdout" data-random-holdout-warning=""
                  actions={() => <Button size="sm" variant="secondary" onclick={() => s.exportSplitStrategy.set('temporal_blocks')}>Switch back to Temporal blocks</Button>}
                >
                  <p class="b-sub">
                    {s.reservedTestTotal.get() > 0
                      ? <>This job has {count(s.reservedTestTotal.get(), 'reserved untouched test frame')}. Random export ignores clip boundaries and test reservations, allowing reserved test frames to enter training with 0 test frames held out.</>
                      : <>This server does not advertise atomic random holdout protection (<code>label_random_holdout_guard</code>). Random export ignores clip boundaries and any concurrently uploaded test reservations, so explicit opt-in is required.</>}
                  </p>
                  <div class="holdout-optin">
                    <Switch id={`${uid}-discard-holdout`} label="Retire the untouched test holdout and mix frames randomly into train/val" bind:checked={s.allowRandomDiscardHoldout} disabled={s.exporting.get()} />
                  </div>
                </Banner>
              ) : s.unreviewedTotal.get() > 0 && s.exportReviewedOnly.get() ? (
                <Banner tone="warn"><span>{count(s.unreviewedTotal.get(), 'unreviewed frame')} will be excluded while Reviewed only is enabled.</span></Banner>
              ) : (
                <Banner tone="ok" data-review-gate-ready=""><span>All reserved test frames are reviewed. Ready to verify splits and export.</span></Banner>
              )}

              <div class="export-controls">
                <Fields columns={2}>
                  <Field label="Dataset name" for={`${uid}-ds-name`}><Input id={`${uid}-ds-name`} bind:value={s.exportDatasetName} placeholder="e.g. court-reviewed-v1" disabled={s.exporting.get()} /></Field>
                  <Field label="Split strategy"><Segmented label="Split strategy" wrap bind:value={s.exportSplitStrategy} options={SPLIT_STRATEGIES} disabled={s.exporting.get()} /></Field>
                </Fields>
                <Fields columns={3}>
                  <Field label="Validation share"><Segmented label="Validation share" bind:value={s.exportValFraction} options={VAL_FRACTIONS} disabled={s.exporting.get()} /></Field>
                  <NumberField label="Guard gap" id={`${uid}-ex-gap`} hint={isTemporal.get() ? undefined : 'Temporal blocks only.'} min={0} max={300} suffix="s" value={s.exportGuardGapSec} disabled={s.exporting.get() || !isTemporal.get()} />
                  <NumberField label="Dedup dHash distance" id={`${uid}-ex-dhash`} min={0} max={64} value={s.exportDedupDhash} disabled={s.exporting.get()} />
                </Fields>
                <Fields columns={2}>
                  <Switch label="Reviewed frames only" hint="Exclude unreviewed frames from training and evaluation." bind:checked={s.exportReviewedOnly} disabled={s.exporting.get()} />
                  <Switch label="Verify dHash collisions with 64×36 local luma" hint="Keep distinct fixed-camera motion frames while blocking real duplicates." bind:checked={s.exportDedupLocalLuma} disabled={s.exporting.get()} />
                </Fields>
              </div>

              {s.previewError.get() ? (
                <ErrorState error={s.previewError.get()} title="Could not preview dataset split" retry={() => s.refreshJobPreview()} compact />
              ) : s.splitPreview.get() ? (
                <div class="preview-card" data-split-preview>
                  <div class="preview-head">
                    <div class="preview-title">
                      <h3 class="group-label">{isTemporal.get() ? 'Live leakage-safe split preview' : 'Live random split preview'}</h3>
                      {s.previewLoading.get() ? <Badge tone="neutral">Updating…</Badge> : null}
                    </div>
                    <Meta>
                      <span>{num(s.splitPreview.get()!.eligible_images)} eligible of {num(s.splitPreview.get()!.total_images)}</span>
                      {s.splitPreview.get()!.min_cross_split_gap_s != null ? <span>Min cross-split gap {s.splitPreview.get()!.min_cross_split_gap_s!.toFixed(1)} s</span> : null}
                      {s.splitPreview.get()!.min_cross_split_dhash_distance != null ? <span>Min dHash gap {s.splitPreview.get()!.min_cross_split_dhash_distance}</span> : null}
                    </Meta>
                  </div>
                  <KpiStrip flush label="Split image counts">
                    <Stat size="sm" label="Train" value={num(s.splitPreview.get()!.train_images)} sub={s.splitPreview.get()!.train_clips?.join(', ') || 'Clips auto'} />
                    <Stat size="sm" label="Val" value={num(s.splitPreview.get()!.val_images)} sub={s.splitPreview.get()!.val_clips?.join(', ') || '—'} />
                    <Stat size="sm" label="Test (untouched)" value={num(s.splitPreview.get()!.test_images)} sub={s.splitPreview.get()!.test_clips?.join(', ') || '—'} />
                    <Stat
                      size="sm" label="Excluded"
                      value={num(s.splitPreview.get()!.excluded_unreviewed + s.splitPreview.get()!.excluded_unlabeled + s.splitPreview.get()!.excluded_near_duplicates + s.splitPreview.get()!.excluded_guard_gap)}
                      sub={`${num(s.splitPreview.get()!.excluded_unreviewed)} unrev · ${num(s.splitPreview.get()!.excluded_near_duplicates)} dup · ${num(s.splitPreview.get()!.excluded_guard_gap)} gap`}
                    />
                  </KpiStrip>
                  {s.splitPreview.get()!.warnings?.length ? (
                    <ul class="preview-warnings"><For each={s.splitPreview.get()!.warnings!} key={(w) => w}>{(w) => <li>{w()}</li>}</For></ul>
                  ) : null}
                </div>
              ) : null}

              {s.exportError.get() ? <ErrorState error={s.exportError.get()} title="Dataset export refused" compact /> : null}

              {s.exportedDataset.get() ? (
                <Banner
                  tone="ok" title={`Exported dataset: ${s.exportedDataset.get()!.name}`} data-exported-dataset=""
                  actions={() => <Button size="sm" variant="ghost" iconRight={ExternalLink} href={href(`/datasets/${s.exportedDataset.get()!.id}`)}>Open dataset</Button>}
                >
                  <Meta>
                    <span>{num(s.exportedDataset.get()!.splits.train)} train</span>
                    <span>{num(s.exportedDataset.get()!.splits.val)} val</span>
                    <span>{num(s.exportedDataset.get()!.splits.test)} test</span>
                  </Meta>
                </Banner>
              ) : null}

              <StepAction reason={exportGateReason.get()} loading={s.exporting.get()} variant={s.exportedDataset.get() ? 'secondary' : 'primary'} icon={Database} data-export-dataset onclick={() => void s.exportReviewedDataset()}>
                Export reviewed dataset
              </StepAction>
            </>
          ) : null}
        </div>
      </Panel>

      <Panel title="2. Fine-tune configuration & explicit launch">
        <div class="stack">
          <Fields columns={2}>
            <Field label="Run name" for={`${uid}-run-name`}><Input id={`${uid}-run-name`} bind:value={s.fineTuneRunName} placeholder="e.g. court-review-ft" disabled={s.startingRun.get()} /></Field>
            {checkpoint(`${uid}-base-model`, 'Base checkpoint model', s.fineTuneBaseModelId, s.fineTuneImgsz)}
          </Fields>
          <Fields columns={4}>
            <NumberField label="Epochs" id={`${uid}-epochs`} min={1} max={500} value={s.fineTuneEpochs} disabled={s.startingRun.get()} />
            <NumberField label="Batch size" id={`${uid}-batch`} min={1} max={256} value={s.fineTuneBatch} disabled={s.startingRun.get()} />
            <NumberField label="Image size" id={`${uid}-imgsz`} min={32} max={2048} step={32} suffix="px" value={s.fineTuneImgsz} disabled={s.startingRun.get()} />
            <NumberField label="Learning rate (lr0)" id={`${uid}-lr0`} min={0.00001} max={1} step={0.0001} value={s.fineTuneLr0} disabled={s.startingRun.get()} />
          </Fields>
          <ChoiceField label="Device" id={`${uid}-device`} value={s.fineTuneDevice} options={deviceOptions.get()} disabled={s.startingRun.get()} />

          {s.fineTuneClassMismatch.get() ? <Banner tone="warn" data-finetune-class-warning=""><span>{s.fineTuneClassMismatch.get()}</span></Banner> : null}
          {s.startRunError.get() ? <ErrorState error={s.startRunError.get()} title="Could not start fine-tuning run" compact /> : null}

          <StepAction reason={fineTuneGateReason.get()} loading={s.startingRun.get()} showBusyReason variant={s.exportedDataset.get() ? 'primary' : 'secondary'} icon={Play} data-open-finetune-confirm onclick={() => s.requestFineTuneConfirmation()}>
            Review & start fine-tune
          </StepAction>

          {s.activeRun.get() ? (
            <div class="run-tracker" data-active-run>
              <div class="run-head">
                <div class="run-title"><span class="name">{s.activeRun.get()!.name}</span><StatusBadge run={s.activeRun.get()!} /></div>
                <div class="run-actions">
                  {runIsActive.get() ? <Button size="sm" variant="danger" icon={Square} loading={s.stoppingRun.get()} onclick={() => void s.stopActiveRun()}>Stop run</Button> : null}
                  <Button size="sm" variant="secondary" iconRight={ExternalLink} href={href(`/runs/${s.activeRun.get()!.id}`)}>Open run</Button>
                  {s.activeRun.get()!.status === 'completed' ? <Button size="sm" variant="primary" iconRight={ArrowRight} onclick={() => s.openRunEvaluation()}>Evaluate before vs after</Button> : null}
                </div>
              </div>
              <Progress value={s.activeRun.get()!.epochs > 0 ? s.activeRun.get()!.epoch / s.activeRun.get()!.epochs : 0} tone={s.activeRun.get()!.status === 'failed' ? 'danger' : s.activeRun.get()!.status === 'completed' ? 'success' : 'accent'} label="Fine-tuning progress" />
              <div class="run-meta num">
                <Meta>
                  <span>Epoch {num(s.activeRun.get()!.epoch)} / {num(s.activeRun.get()!.epochs)}</span>
                  {s.activeRun.get()!.best ? <span>Best mAP50-95 {metric(s.activeRun.get()!.best!.map50_95)} (ep {s.activeRun.get()!.best!.epoch})</span> : null}
                  {s.activeRun.get()!.eta_s != null && runIsActive.get() ? <span>ETA {eta(s.activeRun.get()!.eta_s)}</span> : null}
                  <span>{s.activeRun.get()!.device}</span>
                </Meta>
              </div>
              {s.runWatchError.get() ? <ErrorState error={s.runWatchError.get()} title="Lost live run updates" retry={runIsActive.get() ? () => s.retryRunWatch() : undefined} compact /> : null}
            </div>
          ) : null}
        </div>
      </Panel>

      <Dialog
        bind:open={s.confirmFineTuneOpen} title="Confirm fine-tuning run"
        description="Training starts only after your confirmation. Review the dataset splits, base checkpoint, and schedule below."
        onclose={() => s.cancelFineTuneConfirmation()}
        footer={() => (
          <>
            <Button variant="ghost" data-cancel-finetune onclick={() => s.cancelFineTuneConfirmation()}>Cancel</Button>
            <Button variant="primary" icon={Play} data-confirm-finetune onclick={() => void s.confirmAndStartFineTune()}>Start fine-tuning</Button>
          </>
        )}
      >
        {s.pendingTrainConfig.get() && s.pendingLaunchContext.get() ? (
          <dl class="confirm-summary" data-finetune-confirm-summary>
            <div><dt>Run name</dt><dd>{s.pendingTrainConfig.get()!.name}</dd></div>
            <div><dt>Dataset splits</dt><dd class="num">{s.pendingLaunchContext.get()!.datasetName} ({num(s.pendingLaunchContext.get()!.datasetSplits.train)} train · {num(s.pendingLaunchContext.get()!.datasetSplits.val)} val · {num(s.pendingLaunchContext.get()!.datasetSplits.test)} untouched test)</dd></div>
            <div><dt>Base checkpoint</dt><dd>{s.pendingLaunchContext.get()!.baseModelName} (<Ident value={s.pendingLaunchContext.get()!.baseModelArch} />)</dd></div>
            <div><dt>Schedule</dt><dd class="num">{num(s.pendingTrainConfig.get()!.epochs)} epochs · batch {num(s.pendingTrainConfig.get()!.batch)} · {num(s.pendingTrainConfig.get()!.imgsz)} px · lr0 {s.pendingTrainConfig.get()!.lr0}</dd></div>
            <div><dt>Device</dt><dd>{s.pendingTrainConfig.get()!.device}</dd></div>
          </dl>
        ) : null}
        {s.fineTuneClassMismatch.get() ? <Banner tone="warn" spaced data-confirm-class-warning=""><span>{s.fineTuneClassMismatch.get()}</span></Banner> : null}
      </Dialog>
    </div>
  );
}

css`
  .ft-wrap, .stack { display: grid; gap: var(--space-4); }
  .ft-wrap { gap: var(--space-5); }
  .export-controls { display: grid; gap: var(--space-4); padding-top: var(--space-2); }
  .holdout-optin { padding-top: var(--space-2); }
  .preview-card { display: grid; gap: var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-panel); overflow: hidden; background: var(--bg-panel); }
  .preview-head, .run-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2); }
  .preview-head { padding: var(--space-3) var(--space-4) 0; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .preview-title, .run-title { display: inline-flex; align-items: center; gap: var(--space-2); }
  .run-title { font-weight: var(--weight-semibold); }
  .preview-warnings { padding: 0 var(--space-4) var(--space-3); display: grid; gap: var(--space-1); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .run-tracker { display: grid; gap: var(--space-3); padding: var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-panel); }
  .run-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); }
  .run-meta { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .confirm-summary { display: grid; gap: var(--space-3); }
  .confirm-summary > div { display: grid; gap: 2px; }
  .confirm-summary dt { font-size: var(--type-sm-size); color: var(--text-tertiary); font-weight: var(--weight-medium); }
  .confirm-summary dd { color: var(--text-primary); }
`;
