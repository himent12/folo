// Runs tab & Policies tab for RL Studio: inspect/stop/delete RL runs and download or continue RL from saved policies.
import Activity from '$icons/activity';
import Download from '$icons/download';
import Sparkles from '$icons/sparkles';
import Square from '$icons/square';
import Trash2 from '$icons/trash-2';
import { computed, css, For, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { RlPolicy, RlRun } from '$lib/api/types';
import { ago, bytes, count, num } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import LiveRunMonitor from './LiveRunMonitor';
import { BASE_KIND_LABEL, BASE_KIND_TONE, formatActionSpace, isRlTerminal, rlRunBadgeState } from './state';

export function RlRunsTab(props: {
  runs: RlRun[];
  loading: boolean;
  error: unknown;
  selectedRunId: string | null;
  onSelectRun: (id: string) => void;
  onRefresh: () => void;
  onGoStudio: () => void;
  onContinuePolicy: (policyId: string) => void;
}) {
  const busyId = signal<string | null>(null);
  const selected = computed(() => props.runs.find((r) => r.id === props.selectedRunId) ?? props.runs[0] ?? null);

  async function stopRun(run: RlRun, e: Event) {
    e.stopPropagation();
    busyId.set(run.id);
    try {
      await hub.api.stopRlRun(run.id);
      props.onRefresh();
      toast.info(`Stopped ${run.name}.`);
    } catch (err) {
      toast.error(err, 'Could not stop RL run');
    } finally {
      busyId.set(null);
    }
  }

  async function removeRun(run: RlRun, e: Event) {
    e.stopPropagation();
    busyId.set(run.id);
    try {
      await hub.api.deleteRlRun(run.id);
      props.onRefresh();
      toast.info(`Deleted RL run ${run.name}.`);
    } catch (err) {
      toast.error(err, 'Could not delete RL run');
    } finally {
      busyId.set(null);
    }
  }

  return (
    <div class="tab-stack" data-rl-tab="runs">
      <Panel title="RL training runs" pad="none">
        <table class="table" aria-label="RL training runs">
          {props.runs.length > 0 ? (
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th class="hide-sm">Base model</th>
                <th class="r hide-md">Progress</th>
                <th class="r hide-sm">Mean return</th>
                <th class="r">Actions</th>
              </tr>
            </thead>
          ) : null}
          <tbody>
            {props.error && !props.runs.length ? (
              <TableState cols={6}><ErrorState error={props.error} title="Could not load RL runs" retry={props.onRefresh} /></TableState>
            ) : props.loading && !props.runs.length ? (
              <TableState cols={6}><p role="status">Loading RL runs…</p></TableState>
            ) : props.runs.length === 0 ? (
              <TableState cols={6}>
                <EmptyState
                  icon={Activity}
                  title="No RL runs yet"
                  description="Choose a base model and environments in RL Studio to start training."
                  actions={() => <Button variant="primary" icon={Sparkles} onclick={props.onGoStudio}>Open RL Studio</Button>}
                />
              </TableState>
            ) : (
              <For each={props.runs} key={(r) => r.id}>
                {(r) => {
                  const active = () => !isRlTerminal(r().status);
                  const isSel = () => selected.get()?.id === r().id;
                  return (
                    <tr class="link" class:on={isSel()} tabindex={0} aria-selected={isSel()} onclick={() => props.onSelectRun(r().id)}>
                      <td>
                        <div class="name-col">
                          <span class="name">{r().name}</span>
                          <span class="sub">{`${count(r().env_ids.length, 'env')} · ${ago(r().created)}`}</span>
                        </div>
                      </td>
                      <td><StatusBadge state={rlRunBadgeState(r())} /></td>
                      <td class="hide-sm">
                        <div class="base-col">
                          <Badge tone={BASE_KIND_TONE[r().base_model_kind]}>{BASE_KIND_LABEL[r().base_model_kind]}</Badge>
                          <span>{r().base_model_name}</span>
                        </div>
                      </td>
                      <td class="r hide-md num">{`${r().iteration}/${r().total_iterations}`}</td>
                      <td class="r hide-sm num">{r().mean_return != null ? num(r().mean_return!, 2) : '—'}</td>
                      <td class="r" onclick={(e) => e.stopPropagation()}>
                        <div class="acts">
                          {active() ? (
                            <Button size="sm" variant="danger" icon={Square} aria-label={`Stop ${r().name}`} loading={busyId.get() === r().id} onclick={(e) => void stopRun(r(), e)}>Stop</Button>
                          ) : (
                            <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${r().name}`} loading={busyId.get() === r().id} onclick={(e) => void removeRun(r(), e)} />
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                }}
              </For>
            )}
          </tbody>
        </table>
      </Panel>

      {selected.get() ? (
        <LiveRunMonitor run={selected.get()!} onRefresh={props.onRefresh} onContinuePolicy={props.onContinuePolicy} />
      ) : null}
    </div>
  );
}

export default function PoliciesTab(props: {
  policies: RlPolicy[];
  loading: boolean;
  error: unknown;
  onRefresh: () => void;
  onGoStudio: () => void;
  onContinuePolicy: (policyId: string) => void;
}) {
  const deleting = signal<string | null>(null);

  async function removePolicy(p: RlPolicy) {
    deleting.set(p.id);
    try {
      await hub.api.deleteRlPolicy(p.id);
      props.onRefresh();
      toast.info(`Deleted policy ${p.name}.`);
    } catch (err) {
      toast.error(err, 'Could not delete RL policy');
    } finally {
      deleting.set(null);
    }
  }

  return (
    <div class="tab-stack" data-rl-tab="policies">
      <Panel title="Trained RL policies" pad="none">
        <table class="table" aria-label="Trained RL policies">
          {props.policies.length > 0 ? (
            <thead>
              <tr>
                <th>Policy</th>
                <th class="hide-sm">Base model</th>
                <th class="hide-md">Action space</th>
                <th class="r hide-sm">Mean return</th>
                <th class="r hide-md">Size</th>
                <th class="r">Actions</th>
              </tr>
            </thead>
          ) : null}
          <tbody>
            {props.error && !props.policies.length ? (
              <TableState cols={6}><ErrorState error={props.error} title="Could not load RL policies" retry={props.onRefresh} /></TableState>
            ) : props.loading && !props.policies.length ? (
              <TableState cols={6}><p role="status">Loading policies…</p></TableState>
            ) : props.policies.length === 0 ? (
              <TableState cols={6}>
                <EmptyState
                  icon={Sparkles}
                  title="No trained RL policies yet"
                  description="Finish an RL run to save a reusable .folo policy checkpoint."
                  actions={() => <Button variant="primary" icon={Sparkles} onclick={props.onGoStudio}>Open RL Studio</Button>}
                />
              </TableState>
            ) : (
              <For each={props.policies} key={(p) => p.id}>
                {(p) => (
                  <tr>
                    <td>
                      <div class="name-col">
                        <span class="name">{p().name}</span>
                        <span class="sub">{`${count(p().env_ids.length, 'env')} · ${ago(p().created)}`}</span>
                      </div>
                    </td>
                    <td class="hide-sm">
                      <div class="base-col">
                        <Badge tone={BASE_KIND_TONE[p().base_model_kind]}>{BASE_KIND_LABEL[p().base_model_kind]}</Badge>
                        <span>{p().base_model_name}</span>
                      </div>
                    </td>
                    <td class="hide-md">{formatActionSpace(p().action_space)}</td>
                    <td class="r hide-sm num">{p().mean_return != null ? num(p().mean_return!, 2) : '—'}</td>
                    <td class="r hide-md num">{bytes(p().size_bytes, prefs.units)}</td>
                    <td class="r">
                      <div class="acts">
                        <Button
                          size="sm"
                          variant="primary"
                          icon={Sparkles}
                          href={href(`/rl?base=${encodeURIComponent(`omni-rl:${p().id}`)}`)}
                          onclick={(e) => { e.preventDefault(); props.onContinuePolicy(p().id); }}
                        >
                          Continue RL
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          icon={Download}
                          aria-label={`Download ${p().name} weights`}
                          disabled={hub.mode === 'mock'}
                          title={hub.mode === 'mock' ? 'Binary weights download requires a live server.' : 'Download .folo'}
                          href={hub.mode === 'mock' ? undefined : hub.api.rlPolicyWeightsUrl(p().id)}
                        />
                        <Button
                          size="sm"
                          variant="ghost"
                          icon={Trash2}
                          aria-label={`Delete ${p().name}`}
                          loading={deleting.get() === p().id}
                          onclick={() => void removePolicy(p())}
                        />
                      </div>
                    </td>
                  </tr>
                )}
              </For>
            )}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}

css`
  .tab-stack { display: grid; gap: var(--space-4); }
  .name-col { display: grid; gap: 2px; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .sub { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .base-col { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .acts { display: inline-flex; align-items: center; justify-content: flex-end; gap: var(--space-1); }
`;
