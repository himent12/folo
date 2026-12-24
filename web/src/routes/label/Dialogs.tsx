/** Labeling job dialogs: `AddImagesDialog`, `DatasetDialog` (export YOLO dataset), and `JobDialog` (create/edit job). */
import ArrowLeft from '$icons/arrow-left';
import CircleAlert from '$icons/circle-alert';
import Database from '$icons/database';
import FolderOpen from '$icons/folder-open';
import Plus from '$icons/plus';
import Tags from '$icons/tags';
import TriangleAlert from '$icons/triangle-alert';
import Upload from '$icons/upload';
import X from '$icons/x';
import { bindable, computed, createUniqueId, css, effect, For, Index, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import type { Dataset, LabelDatasetRequest, LabelImage, LabelJob, LabelSplitStrategy, LabelSplitSummary, SystemInfo, UpdateLabelJob } from '$lib/api/types';
import { classColor, media } from '$lib/design/tokens';
import { count, num } from '$lib/format';
import { CLASSES_MAX, classChangeError, classesError, folderPath, folderPathError, INSTRUCTIONS_MAX, JOB_NAME_MAX, LABEL_FEATURE } from '$lib/label';
import { href, router } from '$lib/router';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import ClassChips, { addClasses } from '$lib/ui/ClassChips';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import { DialogStatus } from '$lib/ui/feedback';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Spinner from '$lib/ui/Spinner';
import Switch from '$lib/ui/Switch';
import Tabs from '$lib/ui/Tabs';
import TextArea from '$lib/ui/TextArea';
import { toast } from '$lib/ui/toast';
import Viewfinder from '$lib/ui/Viewfinder';
import { NAME_RE, suggestName, uniqueName } from '../datasets/AddDatasetDialog';
import { distinctClips, hasModelProposals, hasVideoProvenance } from './Provenance';
import { whyNothingAdded, type Uploads } from './UploadStatus';
import { images, leftOutText } from './words';

export const labelUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(LABEL_FEATURE) || (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, LABEL_FEATURE));

export function Unsupported() {
  return (
    <Panel pad="none">
      <EmptyState icon={Tags} title="This server cannot label images"
        description="Labeling asks Claude Code, Codex or Antigravity on the server's machine, so it needs a current `folo serve` started without `--mock`."
        actions={() => <Button icon={ArrowLeft} href={href('/datasets')}>All datasets</Button>} />
    </Panel>
  );
}

function GatedFooter(p: {
  whyHint?: string | null; oncancel: () => void; submit?: { form: string; reason: string | null; loading: boolean; icon?: Parameters<typeof Button>[0]['icon']; label: string } | null;
}) {
  return (
    <>
      {p.whyHint ? <p class="why" data-gate-why>{p.whyHint}</p> : null}
      <Button variant="ghost" onclick={p.oncancel}>Cancel</Button>
      {p.submit ? (
        <Gate reason={p.submit.reason}>
          {(why) => <Button variant="primary" type="submit" form={p.submit!.form} icon={p.submit!.icon} loading={p.submit!.loading} disabled={!!why()} aria-describedby={why()}>{p.submit!.label}</Button>}
        </Gate>
      ) : null}
    </>
  );
}

// ---------- AddImagesDialog ----------
export function AddImagesDialog(props: { open?: boolean; tab?: 'upload' | 'folder'; uploads: Uploads; onbrowse: () => void }) {
  const open = bindable(props, 'open', false), tab = bindable(props, 'tab', 'upload' as 'upload' | 'folder'), uid = createUniqueId();
  const touch = new MediaQuery(TOUCH_ONLY, false), phone = new MediaQuery(media.phone, false);
  const path = signal(''), folder = computed(() => folderPath(path.get()));
  const tried = signal(false), pathError = computed(() => (tried.get() ? folderPathError(folder.get()) : null));
  const busy = signal(false), error = signal<unknown>(undefined), nothing = signal<string | null>(null), dragging = signal(false);

  effect(() => { if (!open.get()) { error.set(undefined); nothing.set(null); tried.set(false); busy.set(false); dragging.set(false); } });

  function drop(e: DragEvent) {
    e.preventDefault(); dragging.set(false);
    const files = [...(e.dataTransfer?.files ?? [])];
    if (files.length) { open.set(false); void props.uploads.files(files); }
  }
  async function submit(e: SubmitEvent) {
    e.preventDefault(); tried.set(true);
    if (!folder.peek() || pathError.peek() || busy.peek()) return;
    busy.set(true); error.set(undefined); nothing.set(null);
    try {
      const answer = await props.uploads.folder(folder.peek());
      if (answer && !answer.added.length) return void nothing.set(whyNothingAdded(answer.skipped));
      open.set(false); path.set('');
    } catch (err) { error.set(err); }
    finally { busy.set(false); }
  }

  return (
    <Dialog
      bind:open={open} title="Add images" description="They join the job as images to label. Duplicates and files that are not images are skipped."
      footer={() => (
        <GatedFooter
          whyHint={tab.get() === 'folder' && !folder.get() ? 'Enter a folder path' : null} oncancel={() => open.set(false)}
          submit={tab.get() === 'folder' ? { form: `${uid}-form`, reason: folder.get() ? null : 'Enter a folder path', loading: busy.get(), icon: FolderOpen, label: 'Add folder' } : null}
        />
      )}
    >
      <div class="tabs"><Tabs label="Where the images are" idPrefix={`${uid}-src`} tabs={[{ value: 'upload', label: 'Upload' }, { value: 'folder', label: 'Server folder' }]} bind:value={tab} /></div>
      <div id={`${uid}-src-panel`} class="panel" role="tabpanel" aria-labelledby={`${uid}-src-${tab.get()}`}>
        {tab.get() === 'upload' ? (
          <div class="drop" class:dragging={dragging.get()} ondragover={(e) => (e.preventDefault(), dragging.set(true))} ondragleave={() => dragging.set(false)} ondrop={drop}>
            <Viewfinder
              dragging={dragging.get()} title={touch.current || phone.current ? 'Choose images from this device' : 'Drop images here'}
              description={() => <>JPEG, PNG, BMP or WebP; large sets go up in parts.</>}
              actions={() => <Button variant="primary" icon={Upload} onclick={() => (open.set(false), props.onbrowse())}>{touch.current || phone.current ? 'Choose images' : 'Browse files'}</Button>}
            />
          </div>
        ) : (
          <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
            <Field label="Folder" for={`${uid}-path`} hint="On the machine running `folo serve`. Its images, in subfolders too, are read in place, never copied or changed." error={pathError.get()}>
              <Input id={`${uid}-path`} bind:value={path} placeholder="e.g. D:/photos/street" icon={FolderOpen} class="mono-input" autocomplete="off" spellcheck={false} />
            </Field>
            {error.get() ? <ErrorState error={error.get()} title="Could not add this folder" compact /> : null}
            {nothing.get() ? <div class="nothing" role="status"><p class="title">Nothing was added</p><p>{nothing.get()}</p></div> : null}
          </form>
        )}
      </div>
    </Dialog>
  );
}

// ---------- DatasetDialog ----------
export interface DatasetDialogProps { open?: boolean; job: LabelJob; images?: readonly LabelImage[]; imagesLoading?: boolean; system?: SystemInfo; oncreated: (ds: Dataset) => void }
const VAL_SHARES = [{ value: '0.1', label: '10%' }, { value: '0.2', label: '20%' }, { value: '0.3', label: '30%' }] as const;
const SPLIT_STRATEGIES: { value: LabelSplitStrategy; label: string }[] = [
  { value: 'random', label: 'Random' },
  { value: 'temporal_blocks', label: 'Temporal blocks' },
];
const PREVIEW_DEBOUNCE_MS = 150;

function parseOptionalNumber(raw: string | number | null | undefined, min: number, max: number, integer: boolean): { value: number | null; error: string | null } {
  if (raw === null || raw === undefined) return { value: null, error: null };
  const v = typeof raw === 'string' ? (raw.trim() === '' ? null : Number(raw.trim())) : raw;
  if (v === null) return { value: null, error: null };
  if (!Number.isFinite(v) || v < min || v > max || (integer && !Number.isInteger(v))) {
    return {
      value: null,
      error: integer ? `Enter a whole number from ${num(min)} to ${num(max)}, or leave blank.` : `Enter ${num(min)} to ${num(max)}, or leave blank.`,
    };
  }
  return { value: v, error: null };
}

function formatGapSec(sec: number): string {
  return `${num(sec, Math.abs(sec - Math.round(sec)) < 1e-6 ? 0 : 1)}s`;
}

function SplitPreview(props: {
  summary: LabelSplitSummary | null;
  busy: boolean;
  error: string | null;
  unsupported: boolean;
  legacyWarning?: string | null;
  onretry?: () => void;
}) {
  const exclusions = computed(() => {
    const s = props.summary;
    if (!s) return [];
    const out: string[] = [];
    if (s.excluded_unreviewed > 0) out.push(`${num(s.excluded_unreviewed)} unreviewed`);
    if (s.excluded_unlabeled > 0) out.push(`${num(s.excluded_unlabeled)} unlabeled`);
    if (s.excluded_guard_gap > 0) out.push(`${num(s.excluded_guard_gap)} guard gap`);
    if (s.excluded_near_duplicates > 0) out.push(`${num(s.excluded_near_duplicates)} near-duplicates`);
    return out;
  });
  const hasAudit = computed(() => {
    const s = props.summary;
    return !!s && (s.min_cross_split_gap_s != null || s.min_cross_split_dhash_distance != null);
  });
  const warnings = computed(() => props.summary?.warnings ?? []);

  return (
    <section class="preview" aria-label="Split preview" data-split-preview>
      <div class="preview-head">
        <span class="group-label">Split preview</span>
        {props.busy ? <span class="preview-sync"><Spinner size={12} /> Updating…</span> : null}
      </div>

      {props.unsupported ? (
        <div class="preview-legacy" data-preview-legacy>
          <p class="preview-quiet">This server exports classic random train/val splits only (split preview and video split safeguards are unsupported).</p>
          {props.legacyWarning ? (
            <p class="preview-err" role="alert"><TriangleAlert size={14} strokeWidth={1.75} class="warn-ico" aria-hidden="true" /><span>{props.legacyWarning}</span></p>
          ) : null}
        </div>
      ) : props.error ? (
        <div class="preview-err-row" data-preview-error>
          <p class="preview-err" role="alert"><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>{props.error}</span></p>
          {props.onretry ? <Button size="sm" variant="ghost" onclick={props.onretry} data-preview-retry>Retry</Button> : null}
        </div>
      ) : props.summary ? (
        <div class="preview-body" class:stale={props.busy}>
          <div class="split-counts">
            <div class="split-stat" class:zero={props.summary.train_images === 0} data-preview-train>
              <span class="split-k">Train</span>
              <span class="split-v num">
                {props.summary.train_images === 0 ? <TriangleAlert size={14} strokeWidth={1.75} class="warn-ico" aria-hidden="true" /> : null}
                {num(props.summary.train_images)}
              </span>
            </div>
            <div class="split-stat" data-preview-val>
              <span class="split-k">Val</span>
              <span class="split-v num">{num(props.summary.val_images)}</span>
            </div>
            <div class="split-stat" data-preview-test>
              <span class="split-k">Untouched test</span>
              <span class="split-v num">{num(props.summary.test_images)}</span>
            </div>
          </div>

          <div class="preview-line" data-preview-exclusions>
            {exclusions.get().length > 0 ? (
              <>
                <span class="preview-k">Excluded</span>
                <Meta><For each={exclusions.get()}>{(item) => <span class="num">{item()}</span>}</For></Meta>
              </>
            ) : <span class="preview-quiet">No images excluded</span>}
          </div>

          {hasAudit.get() ? (
            <div class="preview-line" data-preview-audit>
              <span class="preview-k">Min cross-split</span>
              <Meta>
                {props.summary.min_cross_split_gap_s != null ? <span class="num" data-min-gap>{formatGapSec(props.summary.min_cross_split_gap_s)} gap</span> : null}
                {props.summary.min_cross_split_dhash_distance != null ? <span class="num" data-min-dhash>dHash {num(props.summary.min_cross_split_dhash_distance)} bits</span> : null}
              </Meta>
            </div>
          ) : null}

          {warnings.get().length > 0 ? (
            <ul class="preview-warnings" role="status" data-preview-warnings>
              <For each={warnings.get()}>
                {(w) => <li><TriangleAlert size={14} strokeWidth={1.75} class="warn-ico" aria-hidden="true" /><span>{w()}</span></li>}
              </For>
            </ul>
          ) : null}
        </div>
      ) : (
        <p class="preview-quiet">Checking split…</p>
      )}
    </section>
  );
}

const RESERVED_TEST_WARN_RE = /^\d+ reserved untouched test frame(?:\(s\)|s)? (?:is|are) still unreviewed\b/;

export function DatasetDialog(props: DatasetDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId(), status = new DialogStatus();
  const name = signal(''), val = signal<'0.1' | '0.2' | '0.3'>('0.2');
  const reviewedOnly = signal(false), strategy = signal<LabelSplitStrategy>('random');
  const guardGap = signal<number | null>(15), dedupDist = signal<number | null>(6), localLuma = signal(true);
  const allowRandomDiscardHoldout = signal(false);
  const guardBadInput = signal(false), dedupBadInput = signal(false);
  const valClips = signal<string[]>([]), testClips = signal<string[]>([]);
  const busy = signal(false), touched = signal(false), taken = signal<ReadonlySet<string>>(new Set());
  const preview = signal<LabelSplitSummary | null>(null), previewKey = signal<string | null>(null);
  const previewBusy = signal(false), previewError = signal<string | null>(null), previewUnsupportedEpoch = signal<number | null>(null);
  const previewUnsupported = computed(() => previewUnsupportedEpoch.get() === hub.epoch);
  const previewRetry = signal(0);
  let opening = 0, edited = false, userEditedReviewedOnly = false, userEditedStrategy = false;
  let lookup: Promise<void> = Promise.resolve();
  let pendingPreview: Promise<void> = Promise.resolve();
  let flushPendingPreview: (() => void) | null = null;
  let previewSeq = 0, previewAbort: AbortController | null = null, previewTimer: ReturnType<typeof setTimeout> | undefined;
  let lastNumericKey = '';

  const hasVideo = computed(() => hasVideoProvenance(props.images ?? []));
  const hasModel = computed(() => hasModelProposals(props.images ?? []));
  const isVideoOrModel = computed(() => hasVideo.get() || hasModel.get());
  const reservedTestCount = computed(() =>
    (props.images ?? []).reduce((n, i) => n + (i.provenance?.split_hint === 'test' ? 1 : 0), 0),
  );
  const clips = computed(() => distinctClips(props.images ?? []));
  const activeValClips = computed(() => {
    const avail = new Set(clips.get());
    return valClips.get().filter((c) => avail.has(c));
  });
  const activeTestClips = computed(() => {
    const avail = new Set(clips.get());
    return testClips.get().filter((c) => avail.has(c));
  });
  const imageSplitSig = computed(() =>
    (props.images ?? [])
      .map((i) => `${i.id}:${i.status}:${i.reviewed ? 1 : 0}:${i.provenance?.clip ?? ''}:${i.provenance?.split_hint ?? ''}:${i.provenance?.timestamp_ms ?? ''}`)
      .join('|'),
  );
  const imagesLoading = computed(() => !!props.imagesLoading);
  const legacyServer = computed(() => hub.lacks('label_video_splits') || previewUnsupported.get());
  const hasRandomHoldoutGuard = computed(() =>
    (props.system ? hasFeature(props.system, 'label_random_holdout_guard') : false)
    || (hub.features?.includes('label_random_holdout_guard') ?? false),
  );
  const randomDiscardsHoldout = computed(() =>
    !legacyServer.get()
    && !imagesLoading.get()
    && strategy.get() === 'random'
    && (reservedTestCount.get() > 0 || hasVideo.get()),
  );
  const blockedByRandomHoldout = computed(() => randomDiscardsHoldout.get() && !allowRandomDiscardHoldout.get());
  const jobId = computed(() => props.job.id);

  const stopPreview = () => {
    clearTimeout(previewTimer);
    previewTimer = undefined;
    flushPendingPreview = null;
    previewAbort?.abort();
    previewAbort = null;
    previewSeq++;
  };

  effect(() => {
    if (!open.get()) {
      untrack(() => {
        stopPreview();
        preview.set(null);
        previewKey.set(null);
        previewBusy.set(false);
        previewError.set(null);
        previewUnsupportedEpoch.set(null);
      });
      return;
    }
    void jobId.get();
    untrack(() => {
      const job = props.job, first = NAME_RE.test(job.name) ? job.name : (suggestName(job.name) ?? '');
      const video = hasVideo.peek(), model = hasModel.peek();
      name.set(first); val.set('0.2');
      userEditedReviewedOnly = false; userEditedStrategy = false;
      reviewedOnly.set(video || model);
      strategy.set(video ? 'temporal_blocks' : 'random');
      guardGap.set(15); dedupDist.set(6); localLuma.set(true);
      allowRandomDiscardHoldout.set(false);
      guardBadInput.set(false); dedupBadInput.set(false);
      valClips.set([]); testClips.set([]);
      lastNumericKey = '15|6';
      touched.set(false); busy.set(false); taken.set(new Set()); edited = false;
      preview.set(null); previewKey.set(null); previewError.set(null); previewUnsupportedEpoch.set(null);
      const seq = ++opening;
      lookup = hub.api.datasets().then((list) => {
        if (seq !== opening || !open.peek()) return;
        const names = new Set(list.map((d) => d.name.toLowerCase()));
        taken.set(names);
        if (!edited && first) name.set(uniqueName(first, names));
      }, () => {});
    });
  });

  // If video provenance or model proposals arrive via SSE while the dialog is open on a classic job,
  // switch to the safe defaults unless the user explicitly changed those controls.
  effect(() => {
    if (!open.get()) return;
    const video = hasVideo.get(), videoOrModel = isVideoOrModel.get();
    untrack(() => {
      if (videoOrModel && !userEditedReviewedOnly && !reviewedOnly.peek()) reviewedOnly.set(true);
      if (video && !userEditedStrategy && strategy.peek() !== 'temporal_blocks') strategy.set('temporal_blocks');
    });
  });
  // Reset random holdout opt-in whenever the holdout warning clears (e.g. strategy change or live SSE update).
  effect(() => {
    if (!randomDiscardsHoldout.get()) {
      untrack(() => {
        if (allowRandomDiscardHoldout.peek()) allowRandomDiscardHoldout.set(false);
      });
    }
  });
  onCleanup(() => { opening++; stopPreview(); });

  const temporal = computed(() => !legacyServer.get() && strategy.get() === 'temporal_blocks');
  effect(() => {
    if (!temporal.get()) {
      untrack(() => {
        if (guardBadInput.peek()) guardBadInput.set(false);
        if (dedupBadInput.peek()) dedupBadInput.set(false);
      });
    }
  });
  const guardParsed = computed(() => {
    if (!temporal.get()) return { value: null, error: null };
    if (guardBadInput.get()) return { value: null, error: 'Enter 0 to 86,400, or leave blank.' };
    return parseOptionalNumber(guardGap.get(), 0, 86_400, false);
  });
  const dedupParsed = computed(() => {
    if (!temporal.get()) return { value: null, error: null };
    if (dedupBadInput.get()) return { value: null, error: 'Enter a whole number from 0 to 64, or leave blank.' };
    return parseOptionalNumber(dedupDist.get(), 0, 64, true);
  });
  const paramError = computed(() => guardParsed.get().error ?? dedupParsed.get().error);

  function buildRequest(includeName: boolean): LabelDatasetRequest {
    const valFraction = Number(val.peek());
    const classicDefault = legacyServer.peek() || (!isVideoOrModel.peek() && !reviewedOnly.peek() && strategy.peek() === 'random');
    if (classicDefault) {
      const req: LabelDatasetRequest = includeName
        ? { name: name.peek().trim(), val_fraction: valFraction }
        : { val_fraction: valFraction };
      if (!legacyServer.peek() && hasRandomHoldoutGuard.peek()) req.refuse_discarding_test_holdout = true;
      return req;
    }
    const base: LabelDatasetRequest = {
      ...(includeName ? { name: name.peek().trim() } : {}),
      val_fraction: valFraction,
      reviewed_only: reviewedOnly.peek(),
      split_strategy: strategy.peek(),
    };
    if (strategy.peek() === 'temporal_blocks') {
      base.guard_gap_s = guardParsed.peek().value;
      base.dedup_dhash_distance = dedupParsed.peek().value;
      base.dedup_local_luma = localLuma.peek();
      const vc = activeValClips.peek(), tc = activeTestClips.peek();
      if (vc.length > 0) base.val_clips = [...vc];
      if (tc.length > 0) base.test_clips = [...tc];
    } else if (!allowRandomDiscardHoldout.peek() && hasRandomHoldoutGuard.peek()) {
      base.refuse_discarding_test_holdout = true;
    }
    return base;
  }

  const currentPreviewKey = computed(() => JSON.stringify({
    id: props.job.id,
    images: props.job.counts.images,
    labeled: props.job.counts.labeled,
    pending: props.job.counts.pending,
    failed: props.job.counts.failed,
    imagesSig: imageSplitSig.get(),
    val: val.get(),
    reviewedOnly: reviewedOnly.get(),
    strategy: strategy.get(),
    allowRandomDiscardHoldout: allowRandomDiscardHoldout.get(),
    hasRandomHoldoutGuard: hasRandomHoldoutGuard.get(),
    guard: guardBadInput.get() ? 'bad' : guardGap.get(),
    dedup: dedupBadInput.get() ? 'bad' : dedupDist.get(),
    localLuma: localLuma.get(),
    valClips: activeValClips.get(),
    testClips: activeTestClips.get(),
    epoch: hub.epoch,
  }));

  effect(() => {
    if (!open.get()) return;
    const id = props.job.id;
    const key = currentPreviewKey.get();
    const numericKey = `${guardGap.get() ?? ''}|${dedupDist.get() ?? ''}`;
    const invalid = paramError.get();
    const legacy = legacyServer.get();
    const waitingImages = imagesLoading.get();
    const epochNow = hub.epoch;
    void previewRetry.get();

    untrack(() => {
      stopPreview();
      if (legacy || waitingImages) {
        preview.set(null);
        previewKey.set(null);
        previewBusy.set(false);
        previewError.set(null);
        pendingPreview = Promise.resolve();
        return;
      }
      if (invalid) {
        previewBusy.set(false);
        pendingPreview = Promise.resolve();
        return;
      }
      const debounce = numericKey !== lastNumericKey;
      lastNumericKey = numericKey;
      const run = () => {
        clearTimeout(previewTimer);
        previewTimer = undefined;
        flushPendingPreview = null;
        const seq = ++previewSeq;
        const ctrl = new AbortController();
        previewAbort = ctrl;
        previewBusy.set(true);
        previewError.set(null);
        const req = buildRequest(false);
        pendingPreview = hub.api.previewLabelDataset(id, req, ctrl.signal).then(
          (summary) => {
            if (seq !== previewSeq || ctrl.signal.aborted || !open.peek() || props.job.id !== id || hub.epoch !== epochNow) return;
            preview.set(summary);
            previewKey.set(key);
            previewBusy.set(false);
          },
          (err) => {
            if (seq !== previewSeq || ctrl.signal.aborted || !open.peek() || props.job.id !== id || hub.epoch !== epochNow) return;
            if (err instanceof DOMException && err.name === 'AbortError') return;
            previewBusy.set(false);
            preview.set(null);
            previewKey.set(null);
            if (err instanceof ApiError && (err.status === 404 || err.status === 501)) {
              previewUnsupportedEpoch.set(epochNow);
            } else {
              previewError.set(err instanceof Error ? err.message : 'Could not preview the split.');
            }
          },
        );
      };
      if (debounce) {
        previewBusy.set(true);
        flushPendingPreview = run;
        previewTimer = setTimeout(run, PREVIEW_DEBOUNCE_MS);
      } else {
        run();
      }
    });
  });

  const reviewedBinding = {
    get: () => reviewedOnly.get(),
    set: (v: boolean) => { userEditedReviewedOnly = true; reviewedOnly.set(v); },
  };
  const strategyBinding = {
    get: () => strategy.get(),
    set: (v: LabelSplitStrategy) => {
      userEditedStrategy = true;
      strategy.set(v);
      if (v !== 'random') allowRandomDiscardHoldout.set(false);
    },
  };

  const toggleValClip = (clip: string) => {
    const cur = activeValClips.peek();
    if (cur.includes(clip)) valClips.set(cur.filter((c) => c !== clip));
    else if (!activeTestClips.peek().includes(clip)) valClips.set([...cur, clip]);
  };
  const toggleTestClip = (clip: string) => {
    const cur = activeTestClips.peek();
    if (cur.includes(clip)) testClips.set(cur.filter((c) => c !== clip));
    else if (!activeValClips.peek().includes(clip)) testClips.set([...cur, clip]);
  };

  const exists = computed(() => { const n = name.get().trim(); return n && taken.get().has(n.toLowerCase()) ? n : null; });
  const nameError = computed(() => { const n = name.get(); return !n.trim() ? 'Required.' : NAME_RE.test(n.trim()) ? null : 'Letters, digits, ".", "_" and "-" only (max 64).'; });
  const fixed = computed(() => (nameError.get() && name.get().trim() ? suggestName(name.get()) : null));
  const labeled = computed(() => props.job.counts.labeled), left = computed(() => props.job.counts.pending + props.job.counts.failed);
  const valImages = computed(() => Math.min(Math.max(0, labeled.get() - 1), Math.round(labeled.get() * Number(val.get()))));
  const classicMode = computed(() => legacyServer.get() || (!isVideoOrModel.get() && !reviewedOnly.get() && !temporal.get()));
  const legacySafeguardReason = computed(() => {
    if (!legacyServer.get()) return null;
    const unreviewedProposals = (props.images ?? []).some((i) => i.status === 'labeled' && !i.reviewed && (i.source === 'model' || !!i.provenance));
    if (unreviewedProposals) {
      return 'This server cannot enforce Reviewed truth only or temporal splits. Upgrade the server or review all proposals before exporting.';
    }
    if (reservedTestCount.get() > 0) {
      return 'This server cannot preserve reserved untouched test frames without temporal splits. Upgrade the server or remove reserved test frames before exporting.';
    }
    if (hasVideo.get()) {
      return 'This server cannot enforce temporal splits for video jobs. Upgrade the server before exporting video frames.';
    }
    return null;
  });
  const splitBlockReason = computed(() => {
    if (imagesLoading.get()) return 'Loading job images…';
    if (legacyServer.get()) return legacySafeguardReason.get();
    if (blockedByRandomHoldout.get()) return 'Confirm retiring the untouched test holdout or switch back to Temporal blocks.';
    if (previewError.get()) return 'Split preview failed — retry before creating.';
    if (previewBusy.get() || previewKey.get() !== currentPreviewKey.get()) return 'Checking split preview…';
    const s = preview.get();
    if (!s) return 'Checking split preview…';
    if (s.train_images <= 0) {
      if (s.reviewed_only && s.excluded_unreviewed > 0) {
        return `No reviewed training images (${num(s.excluded_unreviewed)} unreviewed). Review frames first or turn off Reviewed truth only.`;
      }
      return 'No training images remain under these split settings.';
    }
    if (s.reviewed_only && temporal.get()) {
      const holdoutWarn = s.warnings?.find((w) => RESERVED_TEST_WARN_RE.test(w));
      if (holdoutWarn) return holdoutWarn;
    }
    return null;
  });
  const reason = computed(() => (
    !name.get().trim() ? 'Enter a name'
      : touched.get() && nameError.get() ? 'Fix the name first'
      : paramError.get() ? 'Fix the split settings first'
      : splitBlockReason.get()
  ));
  const footerWhy = computed(() => (!name.get().trim() ? 'Enter a name' : paramError.get() ? 'Fix the split settings first' : splitBlockReason.get()));

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (busy.peek() || imagesLoading.peek() || paramError.peek() || blockedByRandomHoldout.peek()) return;
    if (legacyServer.peek() && legacySafeguardReason.peek()) return;
    if (!legacyServer.peek() && previewError.peek()) return;
    if (!legacyServer.peek() && previewKey.peek() === currentPreviewKey.peek() && splitBlockReason.peek()) return;
    busy.set(true); status.clear();
    const seq = opening;
    await lookup;
    if (seq !== opening) return;
    if (!open.peek()) return void busy.set(false);
    if (!legacyServer.peek()) {
      flushPendingPreview?.();
      await pendingPreview;
      if (seq !== opening) return;
      if (!open.peek()) return void busy.set(false);
    }
    touched.set(true);
    if (nameError.peek() || paramError.peek() || splitBlockReason.peek()) return void busy.set(false);
    try {
      const ds = await hub.api.createLabelDataset(props.job.id, buildRequest(true));
      open.set(false); props.oncreated(ds);
    } catch (err) { status.error(err, 'Could not create the dataset'); }
    finally { busy.set(false); }
  }

  return (
    <Dialog
      bind:open={open} title="Create dataset" status={status}
      description="The labeled images become a YOLO dataset you can train on. The job stays, so you can keep labeling."
      footer={() => (
        <GatedFooter
          whyHint={footerWhy.get()} oncancel={() => open.set(false)}
          submit={{ form: `${uid}-form`, reason: reason.get(), loading: busy.get(), icon: Database, label: 'Create dataset' }}
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Name" for={`${uid}-name`} error={touched.get() ? nameError.get() : null} fix={touched.get() && fixed.get() ? { label: `Try ${fixed.get()}`, apply: () => ((edited = true), name.set(fixed.peek()!)) } : null}>
          <Input id={`${uid}-name`} bind:value={name} oninput={() => (edited = true)} autocomplete="off" spellcheck={false} invalid={touched.get() && !!nameError.get()} />
        </Field>
        {exists.get() ? <p class="facts" role="status">A dataset named {exists.get()} exists. This makes another one beside it; that one, and the runs trained on it, stay as they are.</p> : null}

        <Field
          label="Validation share"
          hint={classicMode.get()
            ? `About ${images(labeled.get() - valImages.get())} to train on and ${images(valImages.get())} to check the model with.`
            : 'Target share for validation when clips are not pinned below.'}
        >
          <Segmented label="Validation share" bind:value={val} options={[...VAL_SHARES]} />
        </Field>

        {!legacyServer.get() ? (
          <>
            <Switch
              id={`${uid}-reviewed`}
              label="Reviewed truth only"
              hint="Export only human-reviewed frames and leave unreviewed proposals out."
              bind:checked={reviewedBinding}
            />

            <Field
              label="Split strategy"
              hint={temporal.get()
                ? 'Separates clips and temporal blocks across train, val, and untouched test.'
                : 'Splits eligible images randomly into train and val.'}
            >
              <Segmented label="Split strategy" bind:value={strategyBinding} options={SPLIT_STRATEGIES} />
            </Field>
          </>
        ) : null}

        {temporal.get() ? (
          <div class="temporal-opts" data-temporal-options>
            <div class="two-col">
              <Field label="Guard gap (s)" for={`${uid}-gap`} hint="Leave empty for no gap." error={guardParsed.get().error}>
                <Input id={`${uid}-gap`} type="number" min="0" max="86400" step="1" bind:value={guardGap} oninput={(e) => guardBadInput.set(e.currentTarget.validity.badInput)} placeholder="None" suffix="s" autocomplete="off" invalid={!!guardParsed.get().error} />
              </Field>
              <Field label="Perceptual dedup distance" for={`${uid}-dedup`} hint="0–64 dHash bits; empty = exact SHA-256 only." error={dedupParsed.get().error}>
                <Input id={`${uid}-dedup`} type="number" min="0" max="64" step="1" bind:value={dedupDist} oninput={(e) => dedupBadInput.set(e.currentTarget.validity.badInput)} placeholder="Exact only" autocomplete="off" invalid={!!dedupParsed.get().error} />
              </Field>
            </div>

            <Switch
              id={`${uid}-luma`}
              label="Local motion check (64×36)"
              hint="Keeps fixed-camera frames with moving subjects distinct while blocking repeats."
              bind:checked={localLuma}
            />

            {clips.get().length > 0 ? (
              <div class="clip-overrides">
                <div class="clip-group">
                  <span class="group-label" id={`${uid}-val-clips`}>Validation clips</span>
                  <div class="clip-list" role="group" aria-labelledby={`${uid}-val-clips`}>
                    <For each={clips.get()}>
                      {(clip) => {
                        const on = () => activeValClips.get().includes(clip());
                        const blocked = () => activeTestClips.get().includes(clip());
                        return (
                          <button
                            type="button" class="clip-chip mono" class:on={on()} aria-pressed={on()} disabled={blocked()}
                            title={blocked() ? 'Selected for untouched test' : clip()} data-val-clip={clip()}
                            onclick={() => toggleValClip(clip())}
                          >{clip()}</button>
                        );
                      }}
                    </For>
                  </div>
                </div>
                <div class="clip-group">
                  <span class="group-label" id={`${uid}-test-clips`}>Untouched test clips</span>
                  <div class="clip-list" role="group" aria-labelledby={`${uid}-test-clips`}>
                    <For each={clips.get()}>
                      {(clip) => {
                        const on = () => activeTestClips.get().includes(clip());
                        const blocked = () => activeValClips.get().includes(clip());
                        return (
                          <button
                            type="button" class="clip-chip mono" class:on={on()} aria-pressed={on()} disabled={blocked()}
                            title={blocked() ? 'Selected for validation' : clip()} data-test-clip={clip()}
                            onclick={() => toggleTestClip(clip())}
                          >{clip()}</button>
                        );
                      }}
                    </For>
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        ) : null}

        {randomDiscardsHoldout.get() ? (
          <div class="random-holdout" role="alert" data-random-holdout-warning>
            <div class="random-holdout-head">
              <TriangleAlert size={15} class="warn-ico" aria-hidden="true" />
              <div>
                <p class="random-holdout-title">Random split discards the untouched test holdout</p>
                <p class="random-holdout-text">
                  {reservedTestCount.get() > 0
                    ? `This job has ${count(reservedTestCount.get(), 'reserved untouched test frame')}. Random export ignores clip boundaries and test reservations, allowing reserved test frames to enter training with 0 test frames held out.`
                    : 'Random export ignores clip boundaries and any concurrently uploaded test reservations, allowing frames from the same clip into both train and val. Confirm to proceed with Random split.'}
                </p>
              </div>
            </div>
            <Switch
              id={`${uid}-retire-holdout`}
              label="Retire untouched test holdout and export with Random split"
              bind:checked={allowRandomDiscardHoldout}
            />
          </div>
        ) : null}

        <SplitPreview
          summary={preview.get()}
          busy={previewBusy.get()}
          error={previewError.get()}
          unsupported={legacyServer.get()}
          legacyWarning={legacySafeguardReason.get()}
          onretry={() => previewRetry.set(previewRetry.peek() + 1)}
        />

        <p class="facts">
          {images(labeled.get())} with labels, {num(props.job.counts.boxes)} {props.job.counts.boxes === 1 ? 'box' : 'boxes'}.
          {left.get() ? <> {images(left.get())} without labels {left.get() === 1 ? 'is' : 'are'} left out.</> : null}
        </p>
      </form>
    </Dialog>
  );
}

// ---------- JobDialog ----------
export interface JobDialogProps { open?: boolean; job?: LabelJob; hasBoxes?: boolean; onsave?: (change: UpdateLabelJob) => Promise<unknown> }
const FIX: Record<string, string> = { name: 'Fix the name first', classes: 'Fix the classes first', instructions: 'Shorten the instructions first' };
const sameList = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((x, i) => x === b[i]);

export function JobDialog(props: JobDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId();
  const editing = computed(() => !!props.job), hasBoxes = () => props.hasBoxes ?? false;
  const busy = signal(false), error = signal<unknown>(undefined), touched = signal(false), elsewhere = signal(false);
  const name = signal(''), classes = signal<string[]>([]), draft = signal(''), leftOut = signal<string[]>([]), instructions = signal('');
  let taken = { name: '', classes: [] as string[] }, created = true;

  const jobId = computed(() => props.job?.id);
  effect(() => {
    if (!open.get()) return;
    void jobId.get();
    untrack(() => {
      const job = props.job;
      if (!job) requestAnimationFrame(() => document.getElementById(`${uid}-name`)?.focus());
      if (!job && !created) { error.set(undefined); busy.set(false); return; }
      created = !!job; taken = { name: job?.name ?? '', classes: job ? [...job.classes] : [] };
      elsewhere.set(false); name.set(job?.name ?? ''); classes.set(job ? [...job.classes] : []);
      draft.set(''); leftOut.set([]); instructions.set(''); error.set(undefined); touched.set(false); busy.set(false);
    });
  });

  effect(() => {
    const job = props.job;
    if (!open.get() || !job) return;
    const jobName = job.name, jobClasses = job.classes;
    untrack(() => {
      if (jobName !== taken.name) { if (name.peek() === taken.name) name.set(jobName); else elsewhere.set(true); }
      if (!sameList(jobClasses, taken.classes)) { if (sameList(classes.peek(), taken.classes)) classes.set([...jobClasses]); else elsewhere.set(true); }
      taken = { name: jobName, classes: [...jobClasses] };
    });
  });

  const all = computed(() => (editing.get() ? classes.get().map((c) => c.trim()) : addClasses(classes.get(), draft.get(), CLASSES_MAX)));
  const errs = computed(() => {
    const n = name.get(), ins = instructions.get(), job = props.job;
    return {
      name: !n.trim() ? 'Required.' : n.trim().length > JOB_NAME_MAX ? `At most ${JOB_NAME_MAX} characters.` : null,
      classes: classesError(all.get()) ?? (job ? classChangeError(job.classes, all.get(), hasBoxes()) : null),
      instructions: ins.length > INSTRUCTIONS_MAX ? `At most ${num(INSTRUCTIONS_MAX)} characters (now ${num(ins.length)}).` : null,
    };
  });
  const show = (e: string | null) => (touched.get() ? e : null);
  const missing = computed(() => (!name.get().trim() ? 'Enter a name' : all.get().length === 0 ? 'Add at least one class' : null));
  const shownError = computed(() => (touched.get() ? Object.entries(errs.get()).find(([, e]) => e)?.[0] : undefined));
  const connecting = computed(() => hub.mode === 'connecting');
  const reason = computed(() => (connecting.get() ? 'Connecting to server' : (missing.get() ?? (shownError.get() ? FIX[shownError.get()!] : null))));

  async function submit(e: SubmitEvent) {
    e.preventDefault(); touched.set(true); error.set(undefined);
    if (Object.values(errs.peek()).some(Boolean) || busy.peek() || connecting.peek()) return;
    const epoch = hub.epoch; busy.set(true);
    try {
      if (props.job) {
        if (elsewhere.peek()) return;
        const change: UpdateLabelJob = {}, expect: NonNullable<UpdateLabelJob['expect']> = {};
        if (name.peek().trim() !== taken.name) { change.name = name.peek().trim(); expect.name = taken.name; }
        if (!sameList(all.peek(), taken.classes)) { change.classes = all.peek(); expect.classes = taken.classes; }
        if (change.name !== undefined || change.classes) await props.onsave?.({ ...change, expect });
        if (hub.epoch !== epoch || connecting.peek()) return;
        open.set(false);
      } else {
        const made = await hub.api.createLabelJob({ name: name.peek().trim(), classes: all.peek(), instructions: instructions.peek().trim() });
        if (hub.epoch !== epoch || connecting.peek()) return;
        created = true; open.set(false);
        toast.success('Labeling job created', `${made.name} · ${count(made.classes.length, 'class')}`);
        router.go(`/datasets/label/${made.id}`);
      }
    } catch (err) { if (hub.epoch === epoch && !connecting.peek()) error.set(err); }
    finally { busy.set(false); }
  }

  const classAt = (i: number) => ({ get: () => classes.get()[i] ?? '', set: (v: string) => classes.set(classes.peek().map((c, k) => (k === i ? v : c))) });

  return (
    <Dialog
      bind:open={open} title={editing.get() ? 'Edit job' : 'New labeling job'}
      description={editing.get() ? undefined : 'Name the job and list the classes to find. You’ll add images and choose an agent next.'}
      footer={() => (
        <GatedFooter
          whyHint={missing.get()} oncancel={() => open.set(false)}
          submit={{ form: `${uid}-form`, reason: elsewhere.get() ? 'Reopen to see the latest values' : reason.get() ?? null, loading: busy.get(), icon: editing.get() ? undefined : Plus, label: editing.get() ? 'Save' : 'Create job' }}
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Name" for={`${uid}-name`} error={show(errs.get().name)}>
          <Input id={`${uid}-name`} bind:value={name} placeholder="e.g. street-scenes" autocomplete="off" spellcheck={false} invalid={!!show(errs.get().name)} />
        </Field>
        {editing.get() ? (
          <Field label="Classes" error={show(errs.get().classes)} hint={hasBoxes() ? 'Images have boxes of these classes, so you can rename a class or add one, not remove one.' : 'Rename, add or remove classes.'}>
            <ul class="rows">
              <Index each={classes.get()}>
                {(c, i) => (
                  <li>
                    <span class="sw" style:background={classColor(i)}></span>
                    <Input bind:value={classAt(i)} aria-label={`Class ${i + 1}`} autocomplete="off" spellcheck={false} invalid={!!show(errs.get().classes)} />
                    {!hasBoxes() || i >= (props.job?.classes.length ?? 0) ? (
                      <Button variant="ghost" size="sm" icon={X} aria-label={`Remove ${c() || `class ${i + 1}`}`} onclick={() => classes.set(classes.peek().filter((__, k) => k !== i))} />
                    ) : null}
                  </li>
                )}
              </Index>
            </ul>
            <span class="add"><Button size="sm" icon={Plus} disabled={classes.get().length >= CLASSES_MAX} onclick={() => classes.set([...classes.peek(), ''])}>Add class</Button></span>
          </Field>
        ) : (
          <>
            <Field label="Classes" for={`${uid}-classes`} error={show(errs.get().classes)} hint={leftOut.get().length ? leftOutText(leftOut.get()) : `Press Enter or comma to add. Up to ${CLASSES_MAX}.`}>
              <ClassChips id={`${uid}-classes`} bind:classes={classes} bind:draft={draft} max={CLASSES_MAX} onleftout={(names) => leftOut.set(names)} placeholder="car, person, …" invalid={!!show(errs.get().classes)} />
            </Field>
            <Field label="Instructions for the agent" for={`${uid}-instructions`} error={show(errs.get().instructions)} hint="Optional. Specify what to include or ignore.">
              <TextArea id={`${uid}-instructions`} bind:value={instructions} rows={4} placeholder="e.g. Label every car and pedestrian, also partly hidden ones. Ignore reflections and posters." invalid={!!show(errs.get().instructions)} />
            </Field>
          </>
        )}
        {editing.get() && elsewhere.get() ? <p class="elsewhere" role="status">Changed elsewhere while you edited. Copy your edits, then reopen this dialog to review the latest values.</p> : null}
        {error.get() ? <ErrorState error={error.get()} title={editing.get() ? 'Could not save the job' : 'Could not create the job'} compact /> : null}
      </form>
    </Dialog>
  );
}

css`
  .tabs { margin: 0 calc(var(--space-5) * -1); padding: 0 var(--space-5); border-bottom: 1px solid var(--line-subtle); }
  .tabs :global(.tabs) { border-bottom: 0; }
  .panel { padding-top: var(--space-4); }
  .drop { display: grid; border-radius: var(--radius-lg); background: var(--bg-inset); --vf-pad: var(--space-6); }
  .drop.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .form { display: grid; gap: var(--space-4); }
  .form :global(.seg) { justify-self: start; }
  .form :global(.mono-input input) { font-family: var(--font-mono); font-size: var(--type-sm-size); }
  .form :global(.mono-input input::placeholder) { font-family: var(--font-sans); font-size: var(--type-base-size); color: var(--text-tertiary); }
  .nothing { padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
  .nothing .title { font-weight: var(--weight-medium); color: var(--text-primary); }
  .facts { color: var(--text-secondary); }
  .elsewhere, .why { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .rows { display: grid; gap: var(--space-2); }
  .rows li { display: grid; grid-template-columns: 8px minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); }
  .sw { width: 8px; height: 8px; border-radius: 2px; }
  .add { justify-self: start; margin-top: var(--space-1); }
  .why { margin-right: auto; align-self: center; }
  .temporal-opts { display: grid; gap: var(--space-3); padding: var(--space-3); border: 1px solid var(--line-panel); border-radius: var(--radius-md); background: var(--bg-inset); }
  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); align-items: start; }
  .clip-overrides { display: grid; gap: var(--space-3); }
  .clip-group { display: grid; gap: var(--space-2); }
  .clip-list { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .clip-chip { display: inline-flex; align-items: center; min-height: var(--control-sm); max-width: 100%; padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: var(--bg-panel); color: var(--text-secondary); font-size: var(--type-sm-size); overflow-wrap: anywhere; transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .clip-chip.on { background: var(--bg-active); border-color: var(--text-primary); color: var(--text-primary); font-weight: var(--weight-medium); }
  .clip-chip:disabled { opacity: 0.45; cursor: not-allowed; }
  @media (hover: hover) { .clip-chip:hover:not(:disabled, .on) { background: var(--bg-hover); color: var(--text-primary); } }
  @media (pointer: coarse) { .clip-chip { min-height: 44px; padding: 0 var(--space-3); } }
  .preview { display: grid; gap: var(--space-2); padding: var(--space-3); border: 1px solid var(--line-panel); border-radius: var(--radius-md); background: var(--bg-inset); }
  .preview-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
  .preview-sync { display: inline-flex; align-items: center; gap: var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .preview-body { display: grid; gap: var(--space-2); transition: opacity var(--dur-fast) var(--ease-standard); }
  .preview-body.stale { opacity: 0.65; }
  .split-counts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-2); }
  .split-stat { display: grid; gap: 2px; padding: var(--space-2); border-radius: var(--radius-sm); background: var(--bg-panel); border: 1px solid var(--line-subtle); }
  .split-stat.zero { border-color: var(--warning-solid); }
  .split-k { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .split-v { display: inline-flex; align-items: center; gap: var(--space-1); font-size: var(--type-lg-size); line-height: var(--type-lg-line); font-weight: var(--weight-semibold); color: var(--text-primary); }
  .preview-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .preview-k { color: var(--text-tertiary); flex: none; }
  .preview-quiet { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .preview-legacy { display: grid; gap: var(--space-2); }
  .preview-err-row { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-2); }
  .preview-err { display: flex; align-items: flex-start; gap: var(--space-1); font-size: var(--type-sm-size); color: var(--danger-text); }
  .preview-err :global(svg) { flex-shrink: 0; margin-top: 2px; }
  .preview-warnings { display: grid; gap: var(--space-1); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .preview-warnings li { display: flex; align-items: flex-start; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); }
  .warn-ico { color: var(--warning-text); flex-shrink: 0; margin-top: 1px; }
  .random-holdout { display: grid; gap: var(--space-2); padding: var(--space-3); border: 1px solid var(--danger-solid); border-radius: var(--radius-md); background: color-mix(in srgb, var(--danger-solid) 8%, var(--bg-inset)); }
  .random-holdout-head { display: flex; align-items: flex-start; gap: var(--space-2); }
  .random-holdout-title { font-size: var(--type-sm-size); font-weight: var(--weight-semibold); color: var(--text-primary); }
  .random-holdout-text { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); margin-top: 2px; }
  @media (max-width: 767px) { .why { flex-basis: 100%; } .two-col { grid-template-columns: minmax(0, 1fr); } }
`;
