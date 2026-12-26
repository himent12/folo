// FOLO Studio RL (`#/rl`): train RL policies from any base model with agent-generated environments (Codex, Antigravity, Claude Code).
import ArrowLeft from '$icons/arrow-left';
import Sparkles from '$icons/sparkles';
import { computed, css, effect, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { RL_FEATURE, type GenerateRlEnvsResponse, type LabelAgent, type RlBaseModel, type RlEnv, type RlPolicy, type RlRun } from '$lib/api/types';
import { num } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { PlaygroundSections } from '$lib/shell/PhoneSections';
import { setCrumbs } from '$lib/shell/crumbs';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import Panel from '$lib/ui/Panel';
import Tabs, { type Tab } from '$lib/ui/Tabs';
import AgentEnvGenerator from './rl/AgentEnvGenerator';
import BaseModelSection from './rl/BaseModelSection';
import EnvGallery from './rl/EnvGallery';
import PoliciesTab, { RlRunsTab } from './rl/PoliciesTab';
import RunPanel from './rl/RunPanel';
import { isRlTerminal, type RlTab } from './rl/state';

const VALID_TABS: readonly RlTab[] = ['studio', 'runs', 'policies'];
const parseTab = (raw: string | null): RlTab => (raw && VALID_TABS.includes(raw as RlTab) ? (raw as RlTab) : 'studio');
const isRlUnsupported = (err: unknown) =>
  err instanceof ApiError && ((err.status === 501 && err.code === 'not_implemented') || err.status === 404);

export default function Rl() {
  setCrumbs({ label: 'RL' });

  const tab = signal<RlTab>(parseTab(untrack(() => router.route.query.get('tab'))));
  const selectedBaseId = signal<string | null>(untrack(() => router.route.query.get('base')));
  const selectedEnvIds = signal<string[]>([]);
  const activeRunId = signal<string | null>(null);
  const inspectedRunId = signal<string | null>(null);

  effect(() => {
    if (router.route.name !== 'rl') return;
    const nextTab = parseTab(router.route.query.get('tab'));
    const nextBase = router.route.query.get('base');
    untrack(() => {
      if (tab.get() !== nextTab) tab.set(nextTab);
      if (nextBase && selectedBaseId.get() !== nextBase) selectedBaseId.set(nextBase);
    });
  });

  function navigateRl(nextTab: RlTab, baseId?: string | null) {
    tab.set(nextTab);
    const b = baseId !== undefined ? baseId : selectedBaseId.peek();
    if (baseId !== undefined) selectedBaseId.set(baseId);
    const q = new URLSearchParams();
    if (nextTab !== 'studio') q.set('tab', nextTab);
    if (b) q.set('base', b);
    const qs = q.toString();
    router.go(`/rl${qs ? `?${qs}` : ''}`, { replace: true });
  }

  const system = new Resource((s) => hub.api.system(s));
  const lacksFeature = computed(() => hub.lacks(RL_FEATURE) || (!!system.data && !hasFeature(system.data, RL_FEATURE)));
  const gated = <T,>(fn: (s: AbortSignal) => Promise<T[]>) => (s: AbortSignal) => (lacksFeature.get() ? Promise.resolve<T[]>([]) : fn(s));

  const agents = new Resource(gated<LabelAgent>((s) => hub.api.rlAgents(s)));
  const baseModels = new Resource(gated<RlBaseModel>((s) => hub.api.rlBaseModels(s)));
  const envs = new Resource(gated<RlEnv>((s) => hub.api.rlEnvs(undefined, s)));
  const runs = new Resource(gated<RlRun>((s) => hub.api.rlRuns(s)), { poll: 10_000 });
  const policies = new Resource(gated<RlPolicy>((s) => hub.api.rlPolicies(s)));

  // Auto-select the first available base model when none is chosen or the previous one was removed.
  effect(() => {
    const list = baseModels.data;
    if (!list?.length) return;
    const cur = untrack(() => selectedBaseId.get());
    if (!cur || !list.some((m) => m.id === cur)) selectedBaseId.set(list[0]!.id);
  });

  const unsupported = computed(() =>
    lacksFeature.get() || [agents.error, baseModels.error, envs.error, runs.error, policies.error].some(isRlUnsupported));

  const selectedBase = computed(() => (baseModels.data ?? []).find((m) => m.id === selectedBaseId.get()) ?? null);
  const selectedEnvs = computed(() => {
    const set = new Set(selectedEnvIds.get());
    return (envs.data ?? []).filter((e) => set.has(e.id));
  });
  const activeRun = computed(() => {
    const list = runs.data ?? [];
    const id = activeRunId.get();
    if (id) return list.find((r) => r.id === id) ?? null;
    return list.find((r) => !isRlTerminal(r.status)) ?? null;
  });

  function onGenerated(res: GenerateRlEnvsResponse, autoSelect: boolean) {
    if (autoSelect) {
      const newIds = res.envs.map((e) => e.id);
      selectedEnvIds.set((prev) => [...new Set([...newIds, ...prev])]);
    }
    envs.refresh();
  }

  function toggleEnv(id: string) {
    selectedEnvIds.set((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  function onEnvDeleted(id: string) {
    selectedEnvIds.set((prev) => prev.filter((x) => x !== id));
    envs.refresh();
  }

  function onRunStarted(run: RlRun) {
    activeRunId.set(run.id);
    inspectedRunId.set(run.id);
    runs.refresh();
  }

  function refreshAfterRun() {
    runs.refresh();
    policies.refresh();
    baseModels.refresh();
  }

  function continueFromPolicy(policyId: string) {
    baseModels.refresh();
    navigateRl('studio', `omni-rl:${policyId}`);
  }

  const facts = computed<string[] | null>(() => {
    if (unsupported.get() || !baseModels.data || !envs.data || !runs.data || !policies.data) return null;
    const active = runs.data.filter((r) => !isRlTerminal(r.status)).length;
    return [
      `${num(baseModels.data.length)} ${baseModels.data.length === 1 ? 'base model' : 'base models'}`,
      `${num(envs.data.length)} ${envs.data.length === 1 ? 'env' : 'envs'}`,
      `${num(runs.data.length)} ${runs.data.length === 1 ? 'run' : 'runs'}`,
      `${num(policies.data.length)} ${policies.data.length === 1 ? 'policy' : 'policies'}`,
      active ? `${active} active` : '',
    ].filter(Boolean);
  });

  const tabs = computed<Tab<RlTab>[]>(() => [
    { value: 'studio', label: 'Studio' },
    { value: 'runs', label: 'Runs', meta: runs.data ? String(runs.data.length) : undefined },
    { value: 'policies', label: 'Policies', meta: policies.data ? String(policies.data.length) : undefined },
  ]);

  return (
    <Page
      title="RL Studio"
      sub={facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
      subPhone={facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
    >
      {unsupported.get() ? (
        <Panel pad="none">
          <EmptyState
            icon={Sparkles}
            title="Reinforcement learning is not enabled on this server"
            description="Connect to a server that supports the `rl` feature."
            actions={() => <Button icon={ArrowLeft} href={href('/models')}>Back to Models</Button>}
          />
        </Panel>
      ) : (
        <>
          <PlaygroundSections current="rl" features={hub.features ?? system.data?.features} />
          <Tabs<RlTab> idPrefix="rl" label="RL Studio sections" tabs={tabs.get()} value={tab.get()} onchange={(next) => navigateRl(next)} />
          <div id="rl-panel" role="tabpanel" aria-labelledby={`rl-${tab.get()}`}>
            {tab.get() === 'studio' ? (
              <div class="studio-flow" data-rl-tab="studio">
                <BaseModelSection
                  models={baseModels.data ?? []}
                  loading={!baseModels.data && !baseModels.error}
                  error={baseModels.error}
                  selectedId={selectedBaseId.get()}
                  onSelect={(id) => navigateRl('studio', id)}
                  onRegistered={(m) => { baseModels.refresh(); navigateRl('studio', m.id); }}
                  onRetry={() => baseModels.refresh()}
                />
                <AgentEnvGenerator
                  baseModel={selectedBase.get()}
                  isActiveBase={(id) => tab.peek() === 'studio' && selectedBaseId.peek() === id}
                  selectedIds={selectedEnvIds.get()}
                  agents={agents.data}
                  agentsError={agents.error}
                  retryAgents={() => agents.refresh()}
                  onGenerated={onGenerated}
                />
                <EnvGallery
                  envs={envs.data ?? []}
                  loading={envs.loading || envs.refreshing}
                  error={envs.error ?? envs.stale}
                  selectedIds={selectedEnvIds.get()}
                  loadedSelectionCount={selectedEnvs.get().length}
                  onToggle={toggleEnv}
                  onSelectIds={(ids) => selectedEnvIds.set(ids)}
                  onDeleted={onEnvDeleted}
                  onRetry={() => envs.refresh()}
                />
                <RunPanel
                  baseModel={selectedBase.get()}
                  selectedEnvs={selectedEnvs.get()}
                  selectedCount={selectedEnvIds.get().length}
                  system={system.data}
                  activeRun={activeRun.get()}
                  onStarted={onRunStarted}
                  onRefresh={refreshAfterRun}
                  onContinuePolicy={continueFromPolicy}
                />
              </div>
            ) : tab.get() === 'runs' ? (
              <RlRunsTab
                runs={runs.data ?? []}
                loading={!runs.data && !runs.error}
                error={runs.error}
                selectedRunId={inspectedRunId.get()}
                onSelectRun={(id) => inspectedRunId.set(id)}
                onRefresh={refreshAfterRun}
                onGoStudio={() => navigateRl('studio')}
                onContinuePolicy={continueFromPolicy}
              />
            ) : (
              <PoliciesTab
                policies={policies.data ?? []}
                loading={!policies.data && !policies.error}
                error={policies.error}
                onRefresh={() => { policies.refresh(); baseModels.refresh(); }}
                onGoStudio={() => navigateRl('studio')}
                onContinuePolicy={continueFromPolicy}
              />
            )}
          </div>
        </>
      )}
    </Page>
  );
}

css`
  .studio-flow { display: grid; gap: var(--space-5); }
`;
