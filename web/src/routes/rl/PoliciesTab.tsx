// Runs tab & Policies tab for RL Studio: inspect/stop/delete RL runs and download or continue RL from saved policies.
import Activity from '$icons/activity';
import Sparkles from '$icons/sparkles';
import Square from '$icons/square';
import Trash2 from '$icons/trash-2';
import { computed, css, For, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Resource } from '$lib/api/resource';
import type { RlPolicy, RlRun } from '$lib/api/types';
import { ago, bytes, count, num } from '$lib/format';
import { prefs } from '$lib/prefs';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import { ContinuePolicy, DownloadPolicy } from './Controls';
import LiveRunMonitor from './LiveRunMonitor';
import { BASE_KIND_LABEL, BASE_KIND_TONE, formatActionSpace, isRlTerminal, rlRunBadgeState } from './state';

interface HistoryProps<T> {
  source: Resource<T[]>;
  onRefresh: () => void;
  onGoStudio: () => void;
  onContinuePolicy: (policyId: string) => void;
}

function onRowKey(e: KeyboardEvent, select: () => void) {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
    e.preventDefault();
    select();
  }
}

function historyTable<T extends RlRun | RlPolicy>(
  props: HistoryProps<T>,
  tab: 'runs' | 'policies',
  renderRow: (item: () => T) => JSX.Element,
) {
  const runs = tab === 'runs';
  const title = runs ? 'RL training runs' : 'Trained RL policies';
  const source = props.source;
  return (
    <Panel title={title} pad="none">
      <table class="table" aria-label={title}>
        {source.data?.length ? (
          <thead>
            <tr>
              <th>{runs ? 'Run' : 'Policy'}</th>
              {runs ? <th class="hide-sm">Status</th> : null}
              <th class="hide-sm">Base model</th>
              {runs ? <th class="r hide-md">Progress</th> : <th class="hide-md">Action space</th>}
              <th class="r hide-sm">Mean return</th>
              {runs ? null : <th class="r hide-md">Size</th>}
              <th class="r">Actions</th>
            </tr>
          </thead>
        ) : null}
        <tbody>
          {source.data?.length ? (
            <For each={source.data} key={(row) => row.id}>{(row) => renderRow(row)}</For>
          ) : (
            <TableState cols={6}>
              {source.error ? (
                <ErrorState error={source.error} title={`Could not load RL ${tab}`} retry={props.onRefresh} />
              ) : !source.data ? (
                <p role="status">{runs ? 'Loading RL runs…' : 'Loading policies…'}</p>
              ) : (
                <EmptyState
                  icon={runs ? Activity : Sparkles}
                  title={runs ? 'No RL runs yet' : 'No trained RL policies yet'}
                  description={runs
                    ? 'Choose a base model and environments in RL Studio to start training.'
                    : 'Finish an RL run to save a reusable .folo policy checkpoint.'}
                  actions={() => <Button variant="primary" icon={Sparkles} onclick={props.onGoStudio}>Open RL Studio</Button>}
                />
              )}
            </TableState>
          )}
        </tbody>
      </table>
    </Panel>
  );
}

function nameCell(item: () => RlRun | RlPolicy, extra?: JSX.Element) {
  return (
    <td>
      <div class="name-col">
        <span class="name">{item().name}</span>
        <span class="sub">{`${count(item().env_ids.length, 'env')} · ${ago(item().created)}`}</span>
        {extra ?? null}
      </div>
    </td>
  );
}

function baseCell(item: () => RlRun | RlPolicy) {
  return (
    <td class="hide-sm">
      <div class="base-col">
        <Badge tone={BASE_KIND_TONE[item().base_model_kind]}>{BASE_KIND_LABEL[item().base_model_kind]}</Badge>
        <span>{item().base_model_name}</span>
      </div>
    </td>
  );
}

function returnCell(item: () => RlRun | RlPolicy) {
  return <td class="r hide-sm num">{num(item().mean_return, 2)}</td>;
}

function historyActions(refresh: () => void) {
  const busyId = signal<string | null>(null);
  async function perform(id: string, request: () => Promise<unknown>, success: string, failure: string) {
    busyId.set(id);
    try {
      await request();
      refresh();
      toast.info(success);
    } catch (err) {
      toast.error(err, failure);
    } finally {
      busyId.set(null);
    }
  }
  return { busyId, perform };
}

export function RlRunsTab(props: HistoryProps<RlRun> & {
  selectedRunId: string | null;
  onSelectRun: (id: string) => void;
}) {
  const { busyId, perform } = historyActions(props.onRefresh);
  const selected = computed(() => props.source.data?.find((r) => r.id === props.selectedRunId) ?? props.source.data?.[0] ?? null);

  function act(run: RlRun, event: Event, action: 'stop' | 'delete') {
    event.stopPropagation();
    if (action === 'delete') {
      void perform(run.id, () => hub.api.deleteRlRun(run.id), `Deleted RL run ${run.name}.`, 'Could not delete RL run');
    } else {
      void perform(run.id, () => hub.api.stopRlRun(run.id), `Stopped ${run.name}.`, 'Could not stop RL run');
    }
  }

  return (
    <div class="tab-stack" data-rl-tab="runs">
      {historyTable(props, 'runs', (r) => {
        const isSel = () => selected.get()?.id === r().id;
        return (
          <tr
            class="link"
            class:on={isSel()}
            tabindex={0}
            aria-selected={isSel()}
            onclick={() => props.onSelectRun(r().id)}
            onkeydown={(e) => onRowKey(e, () => props.onSelectRun(r().id))}
          >
            {nameCell(r, <span class="phone-status"><StatusBadge plain state={rlRunBadgeState(r())} /></span>)}
            <td class="hide-sm"><StatusBadge state={rlRunBadgeState(r())} /></td>
            {baseCell(r)}
            <td class="r hide-md num">{`${r().iteration}/${r().total_iterations}`}</td>
            {returnCell(r)}
            <td class="r" onclick={(e) => e.stopPropagation()}>
              <div class="acts">
                {!isRlTerminal(r().status) ? (
                  <Button size="sm" variant="danger" icon={Square} aria-label={`Stop ${r().name}`} loading={busyId.get() === r().id} onclick={(e) => act(r(), e, 'stop')}>Stop</Button>
                ) : (
                  <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${r().name}`} loading={busyId.get() === r().id} onclick={(e) => act(r(), e, 'delete')} />
                )}
              </div>
            </td>
          </tr>
        );
      })}
      {selected.get() ? (
        <LiveRunMonitor run={selected.get()!} onRefresh={props.onRefresh} onContinuePolicy={props.onContinuePolicy} />
      ) : null}
    </div>
  );
}

export default function PoliciesTab(props: HistoryProps<RlPolicy>) {
  const { busyId, perform } = historyActions(props.onRefresh);
  function remove(policy: RlPolicy) {
    void perform(policy.id, () => hub.api.deleteRlPolicy(policy.id), `Deleted policy ${policy.name}.`, 'Could not delete RL policy');
  }

  return (
    <div class="tab-stack" data-rl-tab="policies">
      {historyTable(props, 'policies', (p) => (
        <tr>
          {nameCell(p)}
          {baseCell(p)}
          <td class="hide-md">{formatActionSpace(p().action_space)}</td>
          {returnCell(p)}
          <td class="r hide-md num">{bytes(p().size_bytes, prefs.units)}</td>
          <td class="r">
            <div class="acts">
              <ContinuePolicy id={p().id} onContinue={props.onContinuePolicy} />
              <DownloadPolicy id={p().id} name={p().name} />
              <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${p().name}`}
                loading={busyId.get() === p().id} onclick={() => remove(p())} />
            </div>
          </td>
        </tr>
      ))}
    </div>
  );
}

css`
  .tab-stack { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); }
  .table td:first-child { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .name-col { display: grid; gap: 2px; min-width: 0; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); overflow-wrap: anywhere; }
  .sub { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: normal; }
  .phone-status { display: none; }
  .base-col { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .acts { display: inline-flex; align-items: center; justify-content: flex-end; gap: var(--space-1); }
  @media (max-width: 767px) {
    .table :is(th, td) { padding-inline: var(--space-2); }
    .table td.r { white-space: normal; padding-block: var(--space-2); }
    .phone-status { display: flex; align-items: center; padding-top: 2px; }
    .acts { display: flex; flex-wrap: wrap; }
  }
`;
