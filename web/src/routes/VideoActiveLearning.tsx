// Active learning from video (`#/datasets/label/video`): 4-step workflow from local video scan to honest before/after evaluation.
import ArrowLeft from '$icons/arrow-left';
import Film from '$icons/film';
import RotateCcw from '$icons/rotate-ccw';
import { computed, css } from 'fw';
import { href } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import Tabs, { type Tab } from '$lib/ui/Tabs';
import { Unsupported } from './label/Dialogs';
import BeforeAfterPanel from './video/BeforeAfterPanel';
import FineTunePanel from './video/FineTunePanel';
import FootagePanel from './video/FootagePanel';
import { VERDICT_META, type VideoStep } from './video/helpers';
import ReviewQueuePanel from './video/ReviewQueuePanel';
import { createVideoActiveLearningState } from './video/state';

export default function VideoActiveLearning() {
  setCrumbs({ label: 'Labeling', path: '/datasets/label' }, { label: 'From video' });
  const s = createVideoActiveLearningState();

  const tabs = computed<Tab<VideoStep>[]>(() => {
    const res = s.scanResult.get();
    const queueCount = res ? res.selectedFrames.length + res.representativeFrames.length : 0;
    const ev = s.evalResult.get();
    return [
      { value: 'footage', label: '1. Footage & scan', meta: s.clips.get().length ? String(s.clips.get().length) : undefined },
      { value: 'queue', label: '2. Review queue', meta: queueCount ? String(queueCount) : undefined },
      { value: 'finetune', label: '3. Review gate & fine-tune', meta: s.activeJob.get() ? s.activeJob.get()!.name : undefined },
      { value: 'eval', label: '4. Before / after eval', meta: ev ? VERDICT_META[ev.comparison.verdict].label : undefined },
    ];
  });

  const canReset = computed(() =>
    s.clips.get().length > 0 || !!s.scanResult.get() || !!s.activeJobId.get() || !!s.exportedDataset.get() || !!s.activeRun.get() || !!s.evalResult.get(),
  );

  return (
    <Page
      title="Active learning from video"
      sub={() => <span>Mine uncertain, disappearing, or disagreeing frames from local video, review them in Labeling, then fine-tune and evaluate honestly on held-out footage.</span>}
      subPhone={() => <span>Mine hard frames from video</span>}
      actions={() => (
        <>
          {canReset.get() ? <Button variant="ghost" icon={RotateCcw} data-reset-workflow onclick={() => s.resetAll()}>Reset</Button> : null}
          <Button variant="secondary" icon={ArrowLeft} href={href('/datasets/label')}>Labeling jobs</Button>
        </>
      )}
    >
      {s.unsupported.get() ? (
        <Unsupported />
      ) : s.videoSplitsUnsupported.get() ? (
        <Panel>
          <EmptyState
            icon={Film}
            title="Video active learning requires a newer FOLO server"
            description="This server supports classic image labeling, but lacks video provenance and leakage-safe split preview (label_provenance / label_video_splits). Upgrade folo serve to mine video clips safely."
            actions={() => <Button variant="secondary" icon={ArrowLeft} href={href('/datasets/label')}>Back to Labeling jobs</Button>}
          />
        </Panel>
      ) : s.videoSplitsPending.get() && s.system.error ? (
        <Panel>
          <ErrorState
            error={s.system.error}
            title="Could not confirm server video-labeling capabilities"
            retry={() => s.system.refresh()}
          />
        </Panel>
      ) : (
        <div class="workflow">
          <Tabs label="Video active-learning workflow steps" idPrefix="video-step" bind:value={s.step} tabs={tabs.get()} />
          <div id="video-step-panel" class="step-body" role="tabpanel" aria-labelledby={`video-step-${s.step.get()}`}>
            {s.step.get() === 'footage' ? (
              <FootagePanel s={s} />
            ) : s.step.get() === 'queue' ? (
              <ReviewQueuePanel s={s} />
            ) : s.step.get() === 'finetune' ? (
              <FineTunePanel s={s} />
            ) : (
              <BeforeAfterPanel s={s} />
            )}
          </div>
        </div>
      )}
    </Page>
  );
}

css`
  .workflow { display: grid; gap: var(--space-5); }
  .step-body { min-width: 0; }
  @media (max-width: 767px) {
    .workflow :global(.tabs) { flex-wrap: wrap; gap: 0 var(--space-3); overflow-x: visible; }
    .workflow :global(.tabs button) { max-width: 100%; min-width: 0; }
    .workflow :global(.tabs .meta) { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
  }
`;
