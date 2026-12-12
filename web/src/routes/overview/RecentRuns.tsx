/** Recent runs share a column with their status when the panel is narrow. */
import Activity from '$icons/activity';
import ArrowRight from '$icons/arrow-right';
import { css, For } from 'fw';
import { runProgress } from '$lib/api/progress';
import type { Run } from '$lib/api/types';
import { ago, date, metric } from '$lib/format';
import { failureCause } from '$lib/oom';
import { href, router } from '$lib/router';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import Skeleton from '$lib/ui/Skeleton';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { tooltip } from '$lib/ui/tooltip';

export interface RecentRunsProps {
  all: Run[] | undefined;
  recent: Run[];
  failed: boolean;
  error: unknown;
  retry: () => void;
  dsLabel: (r: Run) => string | null | undefined;
}

export default function RecentRuns(props: RecentRunsProps) {
  return (
    <Panel
      title="Recent runs"
      meta={props.all ? `${props.recent.length} of ${props.all.length}` : undefined}
      pad="none"
      id="recent-runs"
      actions={() => <Button size="sm" variant="ghost" iconRight={ArrowRight} href={href('/runs')}>All runs</Button>}
    >
      <div class="scroll">
        <table class="table" aria-busy={!props.all && !props.failed} aria-label="Recent runs">
          {(props.all ? props.recent.length > 0 : !props.failed) ? (
            <thead>
              <tr>
                <th>Run</th>
                <th class="hide-sm c-arch">Arch · dataset</th>
                <th class="c-state">Status</th>
                <th class="hide-sm" style:width="120px">Progress</th>
                <th class="r c-score">Best mAP50-95</th>
                <th class="r hide-sm c-created" style:width="104px">Created</th>
              </tr>
            </thead>
          ) : null}
          <tbody>
            {props.failed ? (
              <TableState cols={6}><ErrorState error={props.error} retry={props.retry} title="Could not load recent runs" /></TableState>
            ) : !props.all ? (
              <For each={[0, 1, 2, 3, 4, 5]} key={(i) => i}>
                {() => (
                  <tr aria-hidden="true">
                    <td><Skeleton w="min(112px, 100%)" h="12px" /></td>
                    <td class="hide-sm c-arch"><Skeleton w="min(128px, 100%)" h="12px" /></td>
                    <td class="c-state"><Skeleton w="min(72px, 100%)" h="12px" /></td>
                    <td class="hide-sm"><div class="prog"><Skeleton h="4px" /><span><Skeleton w="min(40px, 100%)" h="10px" /></span></div></td>
                    <td class="r"><span class="end"><Skeleton w="min(40px, 100%)" h="12px" /></span></td>
                    <td class="r hide-sm c-created"><span class="end"><Skeleton w="min(56px, 100%)" h="12px" /></span></td>
                  </tr>
                )}
              </For>
            ) : props.recent.length === 0 ? (
              <TableState cols={6}>
                <EmptyState
                  icon={Activity}
                  title={props.all.length > 0 ? 'No other runs' : 'No runs yet'}
                  description={props.all.length > 0 ? 'The run in Training above is your only one. Runs you start next appear here with their progress and best mAP.' : 'Runs you start appear here with their progress and best mAP.'}
                />
              </TableState>
            ) : (
              <For each={props.recent} key={(r) => r.id}>
                {(r) => (
                  <tr class="link" onclick={() => router.go(`/runs/${r().id}`)}>
                    <td>
                      <a class="cut" href={href(`/runs/${r().id}`)} onclick={(e) => e.stopPropagation()} use:tooltip={r().name}>{r().name}</a>
                      <span class="compact-state" use:tooltip={failureCause(r())}><StatusBadge run={r()} plain /></span>
                    </td>
                    <td class="hide-sm c-arch">
                      <span class="cut faint">
                        <Ident value={r().config.arch} />
                        {props.dsLabel(r()) === undefined ? (
                          <span class="ds">{' · '}<Skeleton inline w="72px" h="10px" /></span>
                        ) : props.dsLabel(r()) ? (
                          <span class="ds" use:tooltip={props.dsLabel(r())}>{' · '}{props.dsLabel(r())}</span>
                        ) : null}
                      </span>
                    </td>
                    <td class="c-state" use:tooltip={failureCause(r())}><StatusBadge run={r()} plain /></td>
                    <td class="hide-sm">
                      <div class="prog">
                        <Progress value={runProgress(r())} size="xs" tone={r().status === 'running' ? 'accent' : 'neutral'} label={`${r().name} progress`} />
                        <span class="num faint">{r().epoch} / {r().epochs}</span>
                      </div>
                    </td>
                    <td class="r num">{r().best ? metric(r().best!.map50_95) : <NoValue />}</td>
                    <td class="r num faint hide-sm c-created" title={date(r().created)}>{ago(r().created)}</td>
                  </tr>
                )}
              </For>
            )}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

css`
  .scroll { overflow-x: auto; container-type: inline-size; }
  th.c-state { width: 112px; }
  th.c-score { width: 128px; }
  th.c-arch { width: clamp(156px, 20.5cqw, 216px); }
  .compact-state { display: none; }
  @container (max-width: 749.98px) { .c-arch { display: none; } }
  @container (max-width: 639.98px) { .c-created { display: none; } }
  @container (max-width: 419.98px) {
    .c-state { display: none; }
    .compact-state { display: flex; }
    .table td:first-child { padding-block: var(--space-2); padding-right: var(--space-1); }
    th.c-score { width: 116px; padding-left: var(--space-1); }
    .table .r { padding-right: var(--space-4); }
  }
  .scroll :global(table) { table-layout: fixed; }
  .scroll :global(th) { overflow: hidden; text-overflow: ellipsis; }
  .cut { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .end { display: flex; justify-content: flex-end; }
  .prog { display: flex; align-items: center; gap: var(--space-2); }
  .prog span { flex-shrink: 0; font-size: var(--type-sm-size); min-width: 56px; text-align: right; }
`;
