// Step 2 of Video Active Learning: ranked hard-frame review queue, protected untouched test holdout, filters, and Labeling upload.
import ArrowRight from '$icons/arrow-right';
import Check from '$icons/check';
import CircleCheck from '$icons/circle-check';
import ExternalLink from '$icons/external-link';
import Film from '$icons/film';
import Info from '$icons/info';
import Lock from '$icons/lock';
import RefreshCw from '$icons/refresh-cw';
import TriangleAlert from '$icons/triangle-alert';
import Upload from '$icons/upload';
import { computed, createUniqueId, css, For } from 'fw';
import { count, duration, num } from '$lib/format';
import { CLASSES_MAX } from '$lib/label';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ClassChips, { addClasses } from '$lib/ui/ClassChips';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Segmented, { type SegmentedOption } from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Stat from '$lib/ui/Stat';
import type { SelectedVideoFrame } from '$lib/video/scanner';
import { formatTimestampMs, REASON_META, SPLIT_META, type ReasonFilter, type SplitFilter } from './helpers';
import type { VideoWorkflowState } from './state';

function FrameCard(props: {
  frame: SelectedVideoFrame;
  thumbUrl: string | undefined;
  protectedHoldout: boolean;
  included: boolean;
  onToggle?: () => void;
}) {
  const c = () => props.frame.candidate;
  const split = () => SPLIT_META[c().splitHint];
  const emptyBoxes = () => c().boxes.length === 0;

  return (
    <article
      class="frame-card"
      class:excluded={!props.protectedHoldout && !props.included}
      class:holdout={props.protectedHoldout}
      data-frame-card={c().id}
      data-split={c().splitHint}
    >
      <div class="thumb-wrap">
        {props.thumbUrl
          ? <img src={props.thumbUrl} alt={`${c().clip} at ${formatTimestampMs(c().timestampMs)}`} loading="lazy" />
          : <div class="thumb-empty">No preview</div>}
        <div class="thumb-overlay">
          <Badge tone={split().tone}>{split().label}</Badge>
          {props.protectedHoldout
            ? <Badge tone="accent"><Lock size={12} aria-hidden="true" /> Protected</Badge>
            : <Badge tone="neutral" mono>{c().priorityScore.toFixed(2)}</Badge>}
        </div>
      </div>

      <div class="card-body">
        <div class="card-head">
          <span class="clip-label truncate" title={c().clip}><Ident value={c().clip} kind="id" /></span>
          <span class="ts num">{formatTimestampMs(c().timestampMs)}</span>
        </div>

        <div class="reason-row">
          <For each={c().reasons.length ? c().reasons : []} key={(r) => r}>
            {(r) => <Badge tone={REASON_META[r()].tone}>{REASON_META[r()].label}</Badge>}
          </For>
          {emptyBoxes()
            ? <Badge tone="outline">0 boxes (empty)</Badge>
            : <Badge tone="neutral">{count(c().boxes.length, 'box')}</Badge>}
        </div>

        <p class="detail">{c().detail || (props.protectedHoldout ? 'Sampled independently for untouched test evaluation.' : 'Candidate sampled for review.')}</p>

        <div class="card-foot">
          {props.protectedHoldout ? (
            <span class="protected-note">Always uploaded first for untouched test holdout</span>
          ) : (
            <Button
              size="sm"
              variant={props.included ? 'secondary' : 'ghost'}
              icon={props.included ? Check : undefined}
              aria-pressed={props.included}
              data-toggle-frame={c().id}
              onclick={() => props.onToggle?.()}
            >
              {props.included ? 'Included' : 'Excluded'}
            </Button>
          )}
        </div>
      </div>
    </article>
  );
}

export default function ReviewQueuePanel(props: { s: VideoWorkflowState }) {
  const s = props.s;
  const uid = createUniqueId();

  const reasonOptions = computed<SegmentedOption<ReasonFilter>[]>(() => {
    const res = s.scanResult.get();
    const rc = res?.selection.reasonCounts;
    const total = (res?.selectedFrames.length ?? 0) + (res?.representativeFrames.length ?? 0);
    return [
      { value: 'all', label: 'All', meta: String(total) },
      { value: 'uncertain', label: 'Uncertain', meta: String(rc?.uncertain ?? 0) },
      { value: 'disappeared', label: 'Disappeared', meta: String(rc?.disappeared ?? 0) },
      { value: 'disagreement', label: 'Disagreement', meta: String(rc?.disagreement ?? 0) },
      { value: 'empty_frame', label: 'Empty frame', meta: String(rc?.empty_frame ?? 0) },
      { value: 'representative_holdout', label: 'Untouched test', meta: String(res?.representativeFrames.length ?? 0) },
    ];
  });

  const clipOptions = computed(() => [
    { value: '', label: 'All clips' },
    ...s.availableScanClips.get().map((c) => ({ value: c, label: c })),
  ]);

  const splitOptions = computed<SegmentedOption<SplitFilter>[]>(() => {
    const res = s.scanResult.get();
    const sel = res?.selectedFrames ?? [];
    const rep = res?.representativeFrames ?? [];
    return [
      { value: 'all', label: 'All' },
      { value: 'train', label: 'Train', meta: String(sel.filter((f) => f.candidate.splitHint === 'train').length) },
      { value: 'val', label: 'Val', meta: String(sel.filter((f) => f.candidate.splitHint === 'val').length) },
      { value: 'test', label: 'Test', meta: String(rep.length) },
    ];
  });

  const existingJobOptions = computed(() =>
    (s.labelJobs.data ?? []).map((j) => ({
      value: j.id,
      label: `${j.name} (${count(j.counts.images, 'image')})`,
    })),
  );

  const effectiveClasses = computed(() => addClasses(s.uploadClasses.get(), s.uploadClassDraft.get(), CLASSES_MAX));
  const totalToUpload = computed(() => s.includedHardFrames.get().length + (s.scanResult.get()?.representativeFrames.length ?? 0));

  const uploadGateReason = computed(() => {
    if (s.uploading.get()) return 'Upload in progress';
    if (!s.videoSplitsConfirmed.get()) return 'Confirming server video-labeling capabilities…';
    if (s.uploadPartial.get()) return 'Send remaining frames above to finish the partial upload, or dismiss to start over';
    if (totalToUpload.get() === 0) return 'Include at least one frame to upload';
    if (s.uploadMode.get() === 'new') {
      if (!s.uploadJobName.get().trim()) return 'Enter a labeling job name';
      if (effectiveClasses.get().length === 0) return 'Add at least one class';
    } else if (!s.uploadExistingJobId.get().trim()) {
      return 'Select an existing labeling job';
    }
    const clsCheck = s.uploadClassCheck.get();
    if (clsCheck && !clsCheck.ok) return clsCheck.error;
    return null;
  });

  const classesBinding = {
    get: () => s.uploadClasses.get(),
    set: (next: string[]) => s.setUploadClasses(next),
  };

  return (
    <div class="queue-wrap" data-step-panel="queue">
      {!s.scanResult.get() ? (
        <Panel>
          <EmptyState
            icon={Film}
            title="No scanned video frames yet"
            description="Add local video clips and run a bounded scan in Step 1 to build a ranked review queue."
            actions={() => <Button variant="primary" onclick={() => s.step.set('footage')}>Back to Step 1</Button>}
          />
        </Panel>
      ) : (
        <>
          <KpiStrip label="Video scan summary">
            <Stat
              label="Sampled frames"
              value={num(s.scanResult.get()!.decodedFrames)}
              sub={`${duration(s.scanResult.get()!.elapsedMs / 1000)}${s.scanResult.get()!.usedTracker ? ' · ByteTrack' : ''}`}
            />
            <Stat
              label="Ranked hard frames"
              value={num(s.scanResult.get()!.selectedFrames.length)}
              sub={`${num(s.includedHardFrames.get().length)} included for upload`}
            />
            <Stat
              label="Untouched test holdout"
              value={num(s.scanResult.get()!.representativeFrames.length)}
              sub="Protected · uploaded first"
            />
            <Stat
              label="Filtered out"
              value={num(s.scanResult.get()!.selection.droppedDuplicates + s.scanResult.get()!.selection.droppedGuardGap)}
              sub={`${num(s.scanResult.get()!.selection.droppedDuplicates)} dup · ${num(s.scanResult.get()!.selection.droppedGuardGap)} guard gap`}
            />
          </KpiStrip>

          {s.scanResult.get()!.warnings.length > 0 ? (
            <div class="warn-list" role="status" data-scan-warnings>
              <TriangleAlert size={16} aria-hidden="true" />
              <div>
                <p class="warn-title">Sampling & anti-leakage notes</p>
                <ul>
                  <For each={s.scanResult.get()!.warnings} key={(w) => w}>{(w) => <li>{w()}</li>}</For>
                </ul>
              </div>
            </div>
          ) : null}

          <Panel
            title="Ranked candidates & holdout"
            meta={`${count(s.filteredHardFrames.get().length + s.filteredRepresentativeFrames.get().length, 'frame')} shown`}
            actions={() => (
              <>
                <Button size="sm" variant="ghost" onclick={() => s.includeAllHardFrames()}>Include all hard</Button>
                <Button size="sm" variant="ghost" onclick={() => s.excludeAllHardFrames()}>Exclude all hard</Button>
              </>
            )}
          >
            <div class="filter-bar">
              <Segmented label="Filter by selection reason" wrap size="sm" bind:value={s.reasonFilter} options={reasonOptions.get()} />
              <div class="filter-right">
                {s.availableScanClips.get().length > 1 ? (
                  <span class="clip-pick">
                    <Select label="Filter by source clip" size="sm" value={s.clipFilter.get()} onchange={(v) => s.clipFilter.set(v)} options={clipOptions.get()} />
                  </span>
                ) : null}
                <Segmented label="Filter by split" size="sm" bind:value={s.splitFilter} options={splitOptions.get()} />
              </div>
            </div>

            {s.filteredRepresentativeFrames.get().length > 0 ? (
              <div class="holdout-block" data-holdout-section>
                <div class="section-head">
                  <h3 class="group-label">Untouched representative test holdout ({s.filteredRepresentativeFrames.get().length})</h3>
                  <span class="hint-line">Sampled independently before hard-frame ranking and uploaded first so training frames cannot evict test footage.</span>
                </div>
                <div class="card-grid">
                  <For each={s.filteredRepresentativeFrames.get()} key={(f) => f.candidate.id}>
                    {(f) => (
                      <FrameCard
                        frame={f()}
                        thumbUrl={s.previewUrls.get().get(f().candidate.id)}
                        protectedHoldout
                        included
                      />
                    )}
                  </For>
                </div>
              </div>
            ) : null}

            <div class="hard-block" data-hard-section>
              <div class="section-head">
                <h3 class="group-label">Ranked hard frames ({s.filteredHardFrames.get().length})</h3>
                <span class="hint-line">Ordered by priority score across uncertainty, track disappearances, empty drops, and model disagreement.</span>
              </div>
              {s.filteredHardFrames.get().length === 0 ? (
                <p class="empty-inline">No hard frames match the active filters.</p>
              ) : (
                <div class="card-grid">
                  <For each={s.filteredHardFrames.get()} key={(f) => f.candidate.id}>
                    {(f) => (
                      <FrameCard
                        frame={f()}
                        thumbUrl={s.previewUrls.get().get(f().candidate.id)}
                        protectedHoldout={false}
                        included={!s.excludedIds.get().has(f().candidate.id)}
                        onToggle={() => s.toggleFrameIncluded(f().candidate.id)}
                      />
                    )}
                  </For>
                </div>
              )}
            </div>
          </Panel>

          <Panel title="Send frames to Labeling">
            <div class="upload-form">
              <Segmented
                label="Upload destination"
                wrap
                bind:value={s.uploadMode}
                options={[
                  { value: 'new', label: 'Create new labeling job' },
                  { value: 'existing', label: 'Append to existing job', disabled: existingJobOptions.get().length === 0, tip: existingJobOptions.get().length === 0 ? 'No existing labeling jobs yet' : undefined },
                ]}
              />

              {s.uploadMode.get() === 'new' ? (
                <div class="upload-fields">
                  <Field label="Job name" for={`${uid}-job-name`}>
                    <Input id={`${uid}-job-name`} bind:value={s.uploadJobName} placeholder="e.g. court-review" disabled={s.uploading.get()} />
                  </Field>
                  <Field label="Classes" for={`${uid}-classes`} hint={`Prefilled from the primary detector. Press Enter or comma to add (up to ${CLASSES_MAX}).`}>
                    <ClassChips id={`${uid}-classes`} bind:classes={classesBinding} bind:draft={s.uploadClassDraft} max={CLASSES_MAX} placeholder="person, car, …" />
                  </Field>
                  <Field label="Agent instructions" for={`${uid}-instructions`} optional>
                    <Input id={`${uid}-instructions`} bind:value={s.uploadInstructions} placeholder="Optional guidance for manual or agent review" disabled={s.uploading.get()} />
                  </Field>
                </div>
              ) : (
                <div class="existing-row">
                  <Field label="Existing labeling job" for={`${uid}-existing-job`}>
                    <Select id={`${uid}-existing-job`} bind:value={s.uploadExistingJobId} options={existingJobOptions.get()} disabled={s.uploading.get()} />
                  </Field>
                  <Button size="sm" variant="ghost" icon={RefreshCw} onclick={() => void s.labelJobs.refresh()}>Refresh jobs</Button>
                </div>
              )}

              {s.uploadClassCheck.get() && !s.uploadClassCheck.get()!.ok ? (
                <div class="conflict-banner" role="alert" data-class-map-error>
                  <TriangleAlert size={16} aria-hidden="true" />
                  <div class="conflict-body">
                    <p class="conflict-title">Proposal class mismatch</p>
                    <p>{(s.uploadClassCheck.get() as { ok: false; error: string }).error}</p>
                  </div>
                </div>
              ) : s.uploadClassCheck.get()?.ok && (s.uploadClassCheck.get() as { ok: true; remappedBoxCount: number; remappedPairs: string[] }).remappedBoxCount > 0 ? (
                <div class="remap-banner" role="status" data-class-map-remap>
                  <Info size={16} aria-hidden="true" />
                  <span>
                    Proposals will be remapped by class name to match the target job:{' '}
                    {(s.uploadClassCheck.get() as { ok: true; remappedPairs: string[] }).remappedPairs.join(', ')}.
                  </span>
                </div>
              ) : null}

              {s.uploading.get() && s.uploadProgress.get() ? (
                <div class="upload-progress" role="status">
                  <Progress
                    value={s.uploadProgress.get()!.total > 0 ? s.uploadProgress.get()!.sent / s.uploadProgress.get()!.total : 0}
                    label="Uploading frames to Labeling"
                  />
                  <span class="hint-line num">Uploading {s.uploadProgress.get()!.sent} / {s.uploadProgress.get()!.total} frames (reserved test frames uploaded first)…</span>
                </div>
              ) : null}

              {s.uploadConflict.get() ? (
                <div class="conflict-banner" role="alert" data-test-upload-conflict>
                  <TriangleAlert size={16} aria-hidden="true" />
                  <div class="conflict-body">
                    <p class="conflict-title">Reserved test holdout upload conflict</p>
                    <p>{s.uploadConflict.get()!.message}</p>
                    <p class="conflict-sub">Existing reviewed labels were not modified and export was not started.</p>
                    <ul>
                      <For each={s.uploadConflict.get()!.skippedTestFrames} key={(sk) => sk.file}>
                        {(sk) => <li><Ident value={sk().file} kind="id" /> — {sk().reason}</li>}
                      </For>
                    </ul>
                    <div class="conflict-actions">
                      <Button size="sm" variant="secondary" onclick={() => { s.uploadMode.set('new'); s.uploadConflict.set(null); }}>Create a separate new job instead</Button>
                      <Button size="sm" variant="ghost" iconRight={ExternalLink} href={href(`/datasets/label/${s.uploadConflict.get()!.job.id}?from=video`)}>Inspect job in Labeling</Button>
                    </div>
                  </div>
                </div>
              ) : null}

              {s.uploadPartial.get() ? (
                <div class="partial-banner" role="alert" data-upload-partial>
                  <TriangleAlert size={16} aria-hidden="true" />
                  <div class="conflict-body">
                    <p class="conflict-title">Partial upload saved to {s.uploadPartial.get()!.job.name}</p>
                    <Meta>
                      <span>{count(s.uploadPartial.get()!.added.length, 'frame')} added</span>
                      {s.uploadPartial.get()!.skipped.length ? <span>{count(s.uploadPartial.get()!.skipped.length, 'frame')} skipped</span> : null}
                      <span>{count(s.uploadPartial.get()!.unsentCount, 'frame')} remaining unsent</span>
                    </Meta>
                    <p class="conflict-sub">
                      {(() => { const cause = s.uploadPartial.get()!.cause; return cause instanceof Error ? cause.message : String(cause); })()}
                    </p>
                    <div class="conflict-actions">
                      <Button
                        size="sm"
                        variant="primary"
                        icon={Upload}
                        loading={s.uploading.get()}
                        disabled={s.uploading.get() || !s.videoSplitsConfirmed.get()}
                        data-resume-upload
                        onclick={() => void s.resumePartialUpload()}
                      >
                        Send remaining {count(s.uploadPartial.get()!.unsentCount, 'frame')}
                      </Button>
                      <Button size="sm" variant="secondary" iconRight={ExternalLink} href={href(`/datasets/label/${s.uploadPartial.get()!.job.id}?from=video`)}>
                        Inspect job in Labeling
                      </Button>
                      <Button size="sm" variant="secondary" iconRight={ArrowRight} onclick={() => s.step.set('finetune')}>
                        Continue to Step 3
                      </Button>
                      <Button size="sm" variant="ghost" disabled={s.uploading.get()} data-dismiss-partial onclick={() => s.dismissPartialUpload()}>
                        Dismiss
                      </Button>
                    </div>
                  </div>
                </div>
              ) : null}

              {s.uploadError.get() ? <ErrorState error={s.uploadError.get()} title="Could not upload frames to Labeling" compact /> : null}

              {s.uploadResult.get() ? (
                <div class="success-banner" role="status" data-upload-success>
                  <CircleCheck size={16} aria-hidden="true" />
                  <div class="success-body">
                    <p class="success-title">Uploaded to {s.uploadResult.get()!.job.name}</p>
                    <Meta>
                      <span>{count(s.uploadResult.get()!.added.added.length, 'frame')} added</span>
                      {s.uploadResult.get()!.added.skipped.length ? <span>{count(s.uploadResult.get()!.added.skipped.length, 'frame')} skipped</span> : null}
                      <span>Proposals and provenance preserved</span>
                    </Meta>
                    <div class="success-actions">
                      <Button size="sm" variant="primary" iconRight={ExternalLink} href={href(`/datasets/label/${s.uploadResult.get()!.job.id}?from=video`)} data-open-labeling-job>
                        Review frames in Labeling
                      </Button>
                      <Button size="sm" variant="secondary" iconRight={ArrowRight} onclick={() => s.step.set('finetune')}>
                        Continue to Step 3 (Review gate & fine-tune)
                      </Button>
                    </div>
                  </div>
                </div>
              ) : null}

              <div class="upload-foot">
                <div class="upload-summary">
                  <Meta>
                    <span>{count(s.includedHardFrames.get().length, 'hard frame')}</span>
                    <span>{count(s.scanResult.get()!.representativeFrames.length, 'untouched test frame')} (uploaded first)</span>
                  </Meta>
                  {uploadGateReason.get() && !s.uploading.get() ? <span class="why-text" data-gate-why>{uploadGateReason.get()}</span> : null}
                </div>
                <Gate reason={uploadGateReason.get()}>
                  {(why) => (
                    <Button
                      variant="primary"
                      icon={Upload}
                      loading={s.uploading.get()}
                      disabled={!!why()}
                      aria-describedby={why()}
                      data-upload-labeling
                      onclick={() => void s.uploadToLabeling()}
                    >
                      Upload {totalToUpload.get()} {totalToUpload.get() === 1 ? 'frame' : 'frames'} to Labeling
                    </Button>
                  )}
                </Gate>
              </div>
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}

css`
  .queue-wrap { display: grid; gap: var(--space-5); }
  .warn-list { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-lg); background: var(--warning-muted); border: 1px solid color-mix(in srgb, var(--warning-solid) 35%, var(--line-panel)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .warn-list > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--warning-text); }
  .warn-title { font-weight: var(--weight-semibold); margin-bottom: var(--space-1); }
  .warn-list ul { display: grid; gap: var(--space-1); color: var(--text-secondary); }
  .filter-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-3); padding-bottom: var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .filter-right { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .clip-pick { min-width: 140px; max-width: 220px; }
  .holdout-block, .hard-block { display: grid; gap: var(--space-3); padding-top: var(--space-4); }
  .holdout-block { padding-bottom: var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .section-head { display: grid; gap: 2px; }
  .hint-line { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .empty-inline { color: var(--text-secondary); padding: var(--space-3) 0; }
  .card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(256px, 1fr)); gap: var(--space-3); }
  .frame-card { display: flex; flex-direction: column; border-radius: var(--radius-md); border: 1px solid var(--line-panel); background: var(--bg-panel); overflow: hidden; transition: opacity var(--dur-fast) var(--ease-standard); }
  .frame-card.holdout { border-color: color-mix(in srgb, var(--accent-line) 45%, var(--line-panel)); }
  .frame-card.excluded { opacity: 0.55; }
  .thumb-wrap { position: relative; aspect-ratio: 16 / 9; background: var(--bg-inset); overflow: hidden; border-bottom: 1px solid var(--line-subtle); }
  .thumb-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .thumb-empty { width: 100%; height: 100%; display: grid; place-items: center; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .thumb-overlay { position: absolute; top: var(--space-2); left: var(--space-2); right: var(--space-2); display: flex; justify-content: space-between; gap: var(--space-1); pointer-events: none; }
  .card-body { flex: 1; display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); }
  .card-head { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-2); min-width: 0; }
  .clip-label { min-width: 0; font-size: var(--type-sm-size); }
  .ts { flex-shrink: 0; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .reason-row { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .detail { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); flex: 1; }
  .card-foot { display: flex; align-items: center; justify-content: space-between; padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .protected-note { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .upload-form, .upload-fields { display: grid; gap: var(--space-4); }
  .existing-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: end; gap: var(--space-3); }
  .upload-progress { display: grid; gap: var(--space-2); }
  .conflict-banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-4); border-radius: var(--radius-md); background: var(--danger-muted); border: 1px solid color-mix(in srgb, var(--danger-solid) 45%, var(--line-panel)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .conflict-banner > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--danger-text); }
  .partial-banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-4); border-radius: var(--radius-md); background: var(--warning-muted); border: 1px solid color-mix(in srgb, var(--warning-solid) 45%, var(--line-panel)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .partial-banner > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--warning-text); }
  .conflict-body, .success-body { display: grid; gap: var(--space-2); min-width: 0; }
  .conflict-title, .success-title { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .conflict-sub { color: var(--text-secondary); }
  .conflict-body ul { display: grid; gap: var(--space-1); color: var(--text-secondary); }
  .conflict-actions, .success-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); padding-top: var(--space-1); }
  .success-banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-4); border-radius: var(--radius-md); background: var(--success-muted); border: 1px solid color-mix(in srgb, var(--success-solid) 40%, var(--line-panel)); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .success-banner > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--success-text); }
  .remap-banner { display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); background: var(--bg-raised); border: 1px solid var(--line-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .remap-banner > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--info-text); }
  .upload-foot { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .upload-summary { display: grid; gap: var(--space-1); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .why-text { color: var(--text-tertiary); }
  @media (max-width: 767px) { .existing-row { grid-template-columns: minmax(0, 1fr); } }
`;
