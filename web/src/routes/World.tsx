// World Models (`#/world`): interactive World Playground, episode datasets, training runs, and trained models.
import ArrowLeft from '$icons/arrow-left';
import Globe from '$icons/globe';
import { computed, effect, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { FEATURE_WORLD_MODELS, RL_FEATURE, type WorldCheckpointKind, type WorldDataset, type WorldEnvInfo, type WorldModel, type WorldRun } from '$lib/api/types';
import { num } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { PlaygroundSections } from '$lib/shell/PhoneSections';
import { setCrumbs } from '$lib/shell/crumbs';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import Panel from '$lib/ui/Panel';
import Tabs, { type Tab } from '$lib/ui/Tabs';
import DatasetsTab from './world/DatasetsTab';
import ModelsTab from './world/ModelsTab';
import PlaygroundTab from './world/PlaygroundTab';
import RlLab from './world/RlLab';
import RunsTab from './world/RunsTab';
import type { WorldPlaygroundTarget } from './world/WorldRunDetail';
import type { RunCheckpointTarget } from './world/playgroundState';

type WorldTab = 'playground' | 'datasets' | 'runs' | 'models' | 'rl';

const VALID_TABS: readonly WorldTab[] = ['playground', 'datasets', 'runs', 'models', 'rl'];
const TERMINAL_RUN_STATUS = new Set(['completed', 'failed', 'stopped']);
const parseTab = (raw: string | null): WorldTab => (raw && VALID_TABS.includes(raw as WorldTab) ? (raw as WorldTab) : 'playground');
const parseRunTarget = (q: URLSearchParams): RunCheckpointTarget | null => {
  const runId = q.get('run')?.trim();
  return runId ? { runId, checkpoint: q.get('checkpoint') === 'last' ? 'last' : 'best' } : null;
};
const isWorldUnsupported = (err: unknown) =>
  err instanceof ApiError && ((err.status === 501 && err.code === 'not_implemented') || err.status === 404);

export default function World() {
  setCrumbs({ label: 'World Models' });

  const tab = signal<WorldTab>(parseTab(untrack(() => router.route.query.get('tab'))));
  const queryModelId = signal<string | null>(untrack(() => router.route.query.get('model')));
  const queryRunTarget = signal<RunCheckpointTarget | null>(untrack(() => parseRunTarget(router.route.query)));

  effect(() => {
    if (router.route.name !== 'world') return;
    const nextTab = parseTab(router.route.query.get('tab'));
    const nextModel = router.route.query.get('model');
    const nextRun = parseRunTarget(router.route.query);
    untrack(() => {
      if (tab.get() !== nextTab) tab.set(nextTab);
      if (queryModelId.get() !== nextModel) queryModelId.set(nextModel);
      const cur = queryRunTarget.get();
      if (cur?.runId !== nextRun?.runId || cur?.checkpoint !== nextRun?.checkpoint) queryRunTarget.set(nextRun);
    });
  });

  function selectTab(next: WorldTab, target?: WorldPlaygroundTarget | null) {
    tab.set(next);
    let nextModel = queryModelId.peek(), nextRun = queryRunTarget.peek();
    if (target !== undefined) {
      nextModel = target?.kind === 'model' ? target.modelId : null;
      nextRun = target?.kind === 'run' ? { runId: target.runId, checkpoint: target.checkpoint } : null;
      queryModelId.set(nextModel); queryRunTarget.set(nextRun);
    }
    const q = new URLSearchParams();
    if (next !== 'playground' || nextModel || nextRun) q.set('tab', next);
    if (next === 'playground') {
      if (nextRun) { q.set('run', nextRun.runId); q.set('checkpoint', nextRun.checkpoint); }
      else if (nextModel) q.set('model', nextModel);
    }
    const qs = q.toString();
    router.go(`/world${qs ? `?${qs}` : ''}`, { replace: true });
  }

  const system = new Resource((s) => hub.api.system(s));
  const lacksFeature = computed(() => hub.lacks(FEATURE_WORLD_MODELS) || (!!system.data && !hasFeature(system.data, FEATURE_WORLD_MODELS)));
  const gated = <T,>(fn: (s: AbortSignal) => Promise<T[]>) => (s: AbortSignal) => (lacksFeature.get() ? Promise.resolve<T[]>([]) : fn(s));
  const envs = new Resource(gated<WorldEnvInfo>((s) => hub.api.worldEnvs(s)));
  const datasets = new Resource(gated<WorldDataset>((s) => hub.api.worldDatasets(s)));
  const runs = new Resource(gated<WorldRun>((s) => hub.api.worldRuns(s)), { poll: 10_000 });
  const models = new Resource(gated<WorldModel>((s) => hub.api.worldModels(s)));

  const generateOpen = signal(false), trainingOpen = signal(false);
  effect(() => {
    if (tab.get() !== 'datasets') generateOpen.set(false);
    if (tab.get() !== 'runs') trainingOpen.set(false);
  });
  const setupAction = () => (datasets.error && !datasets.data
    ? <Button onclick={() => selectTab('datasets')}>Check datasets</Button>
    : !datasets.data ? null
      : datasets.data.length
        ? <Button variant="primary" onclick={() => { selectTab('runs'); trainingOpen.set(true); }}>New world run</Button>
        : <Button variant="primary" onclick={() => { selectTab('datasets'); generateOpen.set(true); }}>Generate dataset</Button>);

  let seenRuns: Map<string, { status: string; modelId: string | null }> | null = null;
  effect(() => {
    const list = runs.data;
    if (!list) return;
    const prevMap = seenRuns;
    seenRuns = new Map(list.map((r) => [r.id, { status: r.status, modelId: r.model_id }]));
    if (!prevMap) return;
    if (list.some((r) => {
      const p = prevMap.get(r.id);
      return (TERMINAL_RUN_STATUS.has(r.status) && (!p || !TERMINAL_RUN_STATUS.has(p.status))) || (!!r.model_id && p?.modelId !== r.model_id);
    })) untrack(() => models.refresh());
  });

  const onPlaygroundModelSelect = (id: string) => {
    if (queryRunTarget.peek() !== null || (queryModelId.peek() !== null && queryModelId.peek() !== id)) selectTab('playground', { kind: 'model', modelId: id });
  };
  const onPlaygroundRunCheckpointSelect = (checkpoint: WorldCheckpointKind) => {
    const cur = queryRunTarget.peek();
    if (cur && cur.checkpoint !== checkpoint) selectTab('playground', { kind: 'run', runId: cur.runId, checkpoint });
  };

  const unsupported = computed(() =>
    lacksFeature.get() || [envs.error, datasets.error, runs.error, models.error].some(isWorldUnsupported));

  const facts = computed<string[] | null>(() => {
    if (unsupported.get() || !models.data || !datasets.data || !runs.data) return null;
    const [m, d, r] = [models.data.length, datasets.data.length, runs.data.length];
    const active = runs.data.filter((x) => x.status === 'running' || x.status === 'queued').length;
    return [
      `${num(m)} ${m === 1 ? 'model' : 'models'}`, `${num(d)} ${d === 1 ? 'dataset' : 'datasets'}`,
      `${num(r)} ${r === 1 ? 'run' : 'runs'}`, active ? `${active} active` : '',
    ].filter(Boolean);
  });

  const tabs = computed<Tab<WorldTab>[]>(() => [
    { value: 'playground', label: 'Playground' },
    { value: 'datasets', label: 'Datasets', meta: datasets.data ? String(datasets.data.length) : undefined },
    { value: 'runs', label: 'Runs', meta: runs.data ? String(runs.data.length) : undefined },
    { value: 'models', label: 'Models', meta: models.data ? String(models.data.length) : undefined },
    { value: 'rl', label: 'RL Lab' },
  ]);

  return (
    <Page
      title="World Models"
      sub={tab.get() === 'rl' ? 'Train a policy in a learned world and compare it on held-out simulator episodes.' : facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
      subPhone={tab.get() === 'rl' ? 'Train a policy and replay its decisions.' : facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
    >
      {unsupported.get() ? (
        <Panel pad="none">
          <EmptyState icon={Globe} title="World models are not enabled on this server"
            description="Connect to a server that supports the `world_models` feature."
            actions={() => <Button icon={ArrowLeft} href={href('/playground')}>Back to Playground</Button>} />
        </Panel>
      ) : (
        <>
          <PlaygroundSections current="world" features={hub.features ?? system.data?.features} />
          <Tabs<WorldTab> idPrefix="world" label="World Models sections" tabs={tabs.get()} value={tab.get()} onchange={(next) => selectTab(next)} />
          <div id="world-panel" role="tabpanel" aria-labelledby={`world-${tab.get()}`}>
            {tab.get() === 'playground' ? (
              <PlaygroundTab
                models={(models.data ?? []).filter((m) => m.imgsz > 0)} runs={runs.data ?? []} envs={envs.data ?? []} datasets={datasets.data ?? []}
                runsReady={runs.data !== undefined || runs.error !== undefined} envsReady={envs.data !== undefined || envs.error !== undefined}
                datasetsReady={datasets.data !== undefined || datasets.error !== undefined} loading={!models.data && !models.error} error={models.error}
                initialModelId={queryModelId.get()} initialRunTarget={queryRunTarget.get()}
                onRefresh={() => { models.refresh(); runs.refresh(); envs.refresh(); datasets.refresh(); }}
                onSelectModel={onPlaygroundModelSelect} onSelectRunCheckpoint={onPlaygroundRunCheckpointSelect} setupAction={setupAction}
              />
            ) : tab.get() === 'datasets' ? (
              <DatasetsTab bind:createOpen={generateOpen} datasets={datasets.data ?? []} envs={envs.data ?? []}
                loading={!datasets.data && !datasets.error} error={datasets.error} onRefresh={() => datasets.refresh()} />
            ) : tab.get() === 'runs' ? (
              <RunsTab bind:createOpen={trainingOpen} setupAction={setupAction} runs={runs.data ?? []} datasets={datasets.data ?? []}
                models={models.data ?? []} system={system.data} loading={!runs.data && !runs.error} error={runs.error}
                onRefresh={() => { runs.refresh(); models.refresh(); }} onOpenPlayground={(target) => selectTab('playground', target)} />
            ) : tab.get() === 'rl' ? (
              <RlLab system={system.data} />
            ) : (
              <ModelsTab setupAction={setupAction} models={models.data ?? []} loading={!models.data && !models.error} error={models.error}
                rlEnabled={!hub.lacks(RL_FEATURE) && hasFeature(system.data, RL_FEATURE)}
                onRefresh={() => models.refresh()} onOpenPlayground={(id) => selectTab('playground', { kind: 'model', modelId: id })} />
            )}
          </div>
        </>
      )}
    </Page>
  );
}
