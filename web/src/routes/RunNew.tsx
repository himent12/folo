// New run (`#/runs/new`): the training form (dataset, model, training, augmentation), its estimate, CLI command, and Start.
import Images from '$icons/images';
import Plus from '$icons/plus';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, Key } from 'fw';
import { bytes } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href, router } from '$lib/router';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import AugmentSection from './runnew/AugmentSection';
import DatasetSection from './runnew/DatasetSection';
import ModelSection from './runnew/ModelSection';
import { runNewState, type RunNewState } from './runnew/state';
import { roughBytes } from './runnew/summary';
import { StartDock, SummaryRail, SummarySheet } from './runnew/SummaryRail';
import TrainingSection from './runnew/TrainingSection';

/** New run follows its own URL query while open; a link change re-mounts the form under first-open draft rules. */
export default function RunNew() {
  let shown = '';
  const link = computed(() => (router.route.name === 'run-new' ? (shown = String(router.route.query)) : shown));
  return <Key when={link.get()}>{() => <RunNewForm />}</Key>;
}

function OomNote(props: { s: RunNewState }) {
  const s = props.s;
  const run = () => s.oomRun.get()!;
  const changes = () => s.oomChanges.get();
  const now = () => changes().map((x) => x.now).join(', ');
  const fit = () => s.vramFit.get();
  return (
    <p class="oom-note" role="status">
      <TriangleAlert size={16} aria-hidden="true" />
      <span>
        <a class="link" href={href(`/runs/${run().id}`)}>
          {run().name}
        </a>{' '}
        ran out of GPU memory at{' '}
        {changes().length ? (
          <>
            {changes().map((x) => x.was).join(', ')}.{' '}
            {fit() === 'no' ? (
              <>
                {now().replace(/^batch/, 'Batch')} still won't fit: {roughBytes(s.vram.get())} of {bytes(s.gpuMem.get(), prefs.units)}.
              </>
            ) : fit() === 'fits' || fit() === 'unknown' ? (
              <>
                Now{' '}
                <span class="nowrap">
                  {now()} · {roughBytes(s.vram.get())}
                </span>
                {fit() === 'unknown'
                  ? " · this GPU doesn't report its memory, so the fit can't be checked."
                  : `${s.vramLevel.get() === 'warning' ? `, close to this GPU's ${bytes(s.gpuMem.get(), prefs.units)}` : ''}.`}
              </>
            ) : (
              <>Now {now()}.</>
            )}
          </>
        ) : (
          <>
            batch {run().config.batch}, {run().config.imgsz} px. These are the same settings: lower the batch or image size, or pick a smaller model.
          </>
        )}
      </span>
    </p>
  );
}

function RunNewForm() {
  setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'New run' });
  ownCreateAction();
  const s = runNewState();

  return (
    <Page title="New training run">
      {s.datasets.error && !s.datasets.data ? (
        <ErrorState error={s.datasets.error} retry={() => s.datasets.refresh()} title="Could not load datasets" />
      ) : s.datasets.data && s.datasets.data.length === 0 ? (
        <Panel>
          <EmptyState
            icon={Images}
            title="Add a dataset first"
            description="Runs train on a registered dataset: add a folder or generate a synthetic one."
            actions={() => (
              <>
                <Button variant="primary" icon={Plus} href={href('/datasets?add=folder')}>
                  Add dataset
                </Button>
                <Button href={href('/datasets?add=synthetic')}>Generate sample set</Button>
              </>
            )}
          />
        </Panel>
      ) : (
        <form class="layout" ref={s.formEl} onsubmit={s.submit} novalidate>
          {s.oomRun.get() ? <OomNote s={s} /> : null}
          <div class="form">
            <DatasetSection datasets={s.datasets} bind:datasetId={s.datasetId} dataset={s.dataset.get()} errors={s.errors.get()} />
            <ModelSection s={s} />
            <TrainingSection s={s} />
            <AugmentSection s={s} />
          </div>
          <SummaryRail s={s} />
          <StartDock s={s} />
          <SummarySheet s={s} />
        </form>
      )}
    </Page>
  );
}

css`
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: var(--space-4); align-items: start; }
  .form { display: grid; gap: var(--space-4); min-width: 0; }
  .layout :global([data-jumped]) { outline: 2px solid var(--focus); outline-offset: 4px; border-radius: var(--radius-md); }
  .oom-note {
    grid-column: 1 / -1;
    display: flex;
    align-items: flex-start;
    gap: var(--space-3);
    padding: var(--space-3) var(--space-4);
    background: var(--bg-panel);
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-lg);
    color: var(--text-secondary);
  }
  .oom-note > :global(svg) { flex-shrink: 0; margin-top: 2px; color: var(--warning-text); }
  .oom-note .link { color: var(--text-primary); font-weight: var(--weight-medium); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .oom-note .link:hover { text-decoration-color: var(--text-secondary); }
  @media (max-width: 1279px) {
    .layout { grid-template-columns: minmax(0, 1fr) 300px; }
  }
  @media (max-width: 1023px) {
    .layout { padding-bottom: 64px; grid-template-columns: minmax(0, 1fr); }
  }
`;
