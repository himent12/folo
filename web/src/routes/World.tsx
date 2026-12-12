// World Models (`#/world`): interactive World Playground, episode datasets, training runs, and trained models.
import ArrowLeft from '$icons/arrow-left';
import Globe from '$icons/globe';
import { computed, effect, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import {
  FEATURE_WORLD_MODELS, type WorldCheckpointKind, type WorldDataset, type WorldEnvInfo, type WorldModel, type WorldRun,
} from '$lib/api/types';
import { num } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { setCrumbs } from '$lib/shell/crumbs';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import Panel from '$lib/ui/Panel';
import Tabs, { type Tab } from '$lib/ui/Tabs';
import DatasetsTab from './world/DatasetsTab';
import ModelsTab from './world/ModelsTab';
import PlaygroundTab from './world/PlaygroundTab';
import RunsTab from './world/RunsTab';
import type { WorldPlaygroundTarget } from './world/WorldRunDetail';
import type { RunCheckpointTarget } from './world/playgroundState';

export type WorldTab = 'playground' | 'datasets' | 'runs' | 'models';

const VALID_TABS: readonly WorldTab[] = ['playground', 'datasets', 'runs', 'models'];
const TERMINAL_RUN_STATUS = new Set(['completed', 'failed', 'stopped']);
const parseTab = (raw: string | null): WorldTab => (raw && VALID_TABS.includes(raw as WorldTab) ? (raw as WorldTab) : 'playground');
const parseCheckpoint = (raw: string | null): WorldCheckpointKind => (raw === 'last' ? 'last' : 'best');
function parseRunTarget(q: URLSearchParams): RunCheckpointTarget | null {
  const runId = q.get('run')?.trim();
  return runId ? { runId, checkpoint: parseCheckpoint(q.get('checkpoint')) } : null;
}
const sameRunTarget = (a: RunCheckpointTarget | null, b: RunCheckpointTarget | null) =>
  a?.runId === b?.runId && a?.checkpoint === b?.checkpoint;

function isWorldUnsupported(error: unknown): boolean {
  return error instanceof ApiError && ((error.status === 501 && error.code === 'not_implemented') || error.status === 404);
}

export default function World() {
  setCrumbs({ label: 'World Models' });

  const tab = signal<WorldTab>(parseTab(untrack(() => router.route.query.get('tab'))));
  const queryModelId = signal<string | null>(untrack(() => router.route.query.get('model')));
  const queryRunTarget = signal<RunCheckpointTarget | null>(untrack(() => parseRunTarget(router.route.query)));

  // Sync URL query params <-> active tab and playground model/run selection
  effect(() => {
    if (router.route.name !== 'world') return;
    const nextTab = parseTab(router.route.query.get('tab'));
    const nextModel = router.route.query.get('model');
    const nextRun = parseRunTarget(router.route.query);
    untrack(() => {
      if (tab.get() !== nextTab) tab.set(nextTab);
      if (queryModelId.get() !== nextModel) queryModelId.set(nextModel);
      if (!sameRunTarget(queryRunTarget.get(), nextRun)) queryRunTarget.set(nextRun);
    });
  });

  function selectTab(next: WorldTab, target?: WorldPlaygroundTarget | null) {
    tab.set(next);
    let nextModel = queryModelId.peek();
    let nextRun = queryRunTarget.peek();
    if (target !== undefined) {
      if (target === null) {
        nextModel = null;
        nextRun = null;
      } else if (target.kind === 'model') {
        nextModel = target.modelId;
        nextRun = null;
      } else {
        nextModel = null;
        nextRun = { runId: target.runId, checkpoint: target.checkpoint };
      }
      queryModelId.set(nextModel);
      queryRunTarget.set(nextRun);
    }
    const q = new URLSearchParams();
    if (next !== 'playground' || nextModel || nextRun) q.set('tab', next);
    if (next === 'playground') {
      if (nextRun) {
        q.set('run', nextRun.runId);
        q.set('checkpoint', nextRun.checkpoint);
      } else if (nextModel) {
        q.set('model', nextModel);
      }
    }
    const qs = q.toString();
    router.go(`/world${qs ? `?${qs}` : ''}`, { replace: true });
  }

  const system = new Resource((s) => hub.api.system(s));
  const lacksFeature = computed(() =>
    hub.lacks(FEATURE_WORLD_MODELS) || (!!system.data && !hasFeature(system.data, FEATURE_WORLD_MODELS)),
  );

  const envs = new Resource((s) => (lacksFeature.get() ? Promise.resolve<WorldEnvInfo[]>([]) : hub.api.worldEnvs(s)));
  const datasets = new Resource((s) => (lacksFeature.get() ? Promise.resolve<WorldDataset[]>([]) : hub.api.worldDatasets(s)));
  const runs = new Resource((s) => (lacksFeature.get() ? Promise.resolve<WorldRun[]>([]) : hub.api.worldRuns(s)), { poll: 10_000 });
  const models = new Resource((s) => (lacksFeature.get() ? Promise.resolve<WorldModel[]>([]) : hub.api.worldModels(s)));

  // Empty tabs open the next useful dialog directly. Clear the previous
  // dialog on tab navigation, including Back, so it cannot reopen on return.
  const generateOpen = signal(false), trainingOpen = signal(false);
  effect(() => {
    if (tab.get() !== 'datasets') generateOpen.set(false);
    if (tab.get() !== 'runs') trainingOpen.set(false);
  });
  const setupAction = () => datasets.error && !datasets.data
    ? <Button onclick={() => selectTab('datasets')}>Check datasets</Button>
    : !datasets.data ? null
      : datasets.data.length
        ? <Button variant="primary" onclick={() => { selectTab('runs'); trainingOpen.set(true); }}>New world run</Button>
        : <Button variant="primary" onclick={() => { selectTab('datasets'); generateOpen.set(true); }}>Generate dataset</Button>;

  // Refresh the world model catalog whenever a run transitions to terminal or publishes a new model_id
  let seenRuns: Map<string, { status: string; modelId: string | null }> | null = null;
  effect(() => {
    const list = runs.data;
    if (!list) return;
    if (!seenRuns) {
      seenRuns = new Map(list.map((r) => [r.id, { status: r.status, modelId: r.model_id }]));
      return;
    }
    let shouldRefreshModels = false;
    for (const r of list) {
      const prev = seenRuns.get(r.id);
      const becameTerminal = TERMINAL_RUN_STATUS.has(r.status) && (!prev || !TERMINAL_RUN_STATUS.has(prev.status));
      const gainedModel = !!r.model_id && (!prev || prev.modelId !== r.model_id);
      if (becameTerminal || gainedModel) shouldRefreshModels = true;
    }
    seenRuns = new Map(list.map((r) => [r.id, { status: r.status, modelId: r.model_id }]));
    if (shouldRefreshModels) untrack(() => models.refresh());
  });

  function onPlaygroundModelSelect(id: string) {
    if (queryRunTarget.peek() !== null || (queryModelId.peek() !== null && queryModelId.peek() !== id)) {
      selectTab('playground', { kind: 'model', modelId: id });
    }
  }

  function onPlaygroundRunCheckpointSelect(checkpoint: WorldCheckpointKind) {
    const cur = queryRunTarget.peek();
    if (cur && cur.checkpoint !== checkpoint) {
      selectTab('playground', { kind: 'run', runId: cur.runId, checkpoint });
    }
  }

  const unsupported = computed(() =>
    lacksFeature.get()
    || isWorldUnsupported(envs.error)
    || isWorldUnsupported(datasets.error)
    || isWorldUnsupported(runs.error)
    || isWorldUnsupported(models.error),
  );

  const facts = computed<string[] | null>(() => {
    if (unsupported.get()) return null;
    const m = models.data, d = datasets.data, r = runs.data;
    if (!m || !d || !r) return null;
    const active = r.filter((x) => x.status === 'running' || x.status === 'queued').length;
    return [
      `${num(m.length)} ${m.length === 1 ? 'model' : 'models'}`,
      `${num(d.length)} ${d.length === 1 ? 'dataset' : 'datasets'}`,
      `${num(r.length)} ${r.length === 1 ? 'run' : 'runs'}`,
      active ? `${active} active` : '',
    ].filter(Boolean);
  });

  const tabs = computed<Tab<WorldTab>[]>(() => [
    { value: 'playground', label: 'Playground' },
    { value: 'datasets', label: 'Datasets', meta: datasets.data ? String(datasets.data.length) : undefined },
    { value: 'runs', label: 'Runs', meta: runs.data ? String(runs.data.length) : undefined },
    { value: 'models', label: 'Models', meta: models.data ? String(models.data.length) : undefined },
  ]);

  return (
    <Page
      title="World Models"
      sub={facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
      subPhone={facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
    >
      {/* The phone tab bar already links back to Playground. Keep one row of local tabs here. */}
      {unsupported.get() ? (
        <Panel pad="none">
          <EmptyState
            icon={Globe}
            title="World models are not enabled on this server"
            description="Connect to a server that supports the `world_models` feature."
            actions={() => <Button icon={ArrowLeft} href={href('/playground')}>Back to Playground</Button>}
          />
        </Panel>
      ) : (
        <>
          <Tabs<WorldTab>
            idPrefix="world"
            label="World Models sections"
            tabs={tabs.get()}
            value={tab.get()}
            onchange={(next) => selectTab(next)}
          />

          <div id="world-panel" role="tabpanel" aria-labelledby={`world-${tab.get()}`}>
            {tab.get() === 'playground' ? (
              <PlaygroundTab
                models={(models.data ?? []).filter((m) => m.imgsz > 0)}
                runs={runs.data ?? []}
                envs={envs.data ?? []}
                datasets={datasets.data ?? []}
                runsReady={runs.data !== undefined || runs.error !== undefined}
                envsReady={envs.data !== undefined || envs.error !== undefined}
                datasetsReady={datasets.data !== undefined || datasets.error !== undefined}
                loading={!models.data && !models.error}
                error={models.error}
                initialModelId={queryModelId.get()}
                initialRunTarget={queryRunTarget.get()}
                onRefresh={() => { models.refresh(); runs.refresh(); envs.refresh(); datasets.refresh(); }}
                onSelectModel={onPlaygroundModelSelect}
                onSelectRunCheckpoint={onPlaygroundRunCheckpointSelect}
                setupAction={setupAction}
              />
            ) : tab.get() === 'datasets' ? (
              <DatasetsTab
                bind:createOpen={generateOpen}
                datasets={datasets.data ?? []}
                envs={envs.data ?? []}
                loading={!datasets.data && !datasets.error}
                error={datasets.error}
                onRefresh={() => datasets.refresh()}
              />
            ) : tab.get() === 'runs' ? (
              <RunsTab
                bind:createOpen={trainingOpen}
                setupAction={setupAction}
                runs={runs.data ?? []}
                datasets={datasets.data ?? []}
                models={models.data ?? []}
                system={system.data}
                loading={!runs.data && !runs.error}
                error={runs.error}
                onRefresh={() => { runs.refresh(); models.refresh(); }}
                onOpenPlayground={(target) => selectTab('playground', target)}
              />
            ) : (
              <ModelsTab
                setupAction={setupAction}
                models={models.data ?? []}
                loading={!models.data && !models.error}
                error={models.error}
                onRefresh={() => models.refresh()}
                onOpenPlayground={(id) => selectTab('playground', { kind: 'model', modelId: id })}
              />
            )}
          </div>
        </>
      )}
    </Page>
  );
}
