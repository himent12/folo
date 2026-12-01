/** Active non-training server work shown under Overview's Training card: cloud termination warnings, labeling, benchmarks, and loops. */
import ArrowRight from '$icons/arrow-right';
import { computed, css, For, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { abortError } from '$lib/api/share';
import type { BenchEntry, BenchLoop, CloudInstance, SystemInfo } from '$lib/api/types';
import { BENCH_FEATURE } from '$lib/bench/rules';
import { hasCloud } from '$lib/cloud';
import { count, num } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { href } from '$lib/router';
import StatusBadge, { type OwnStatus } from '$lib/ui/StatusBadge';
import { loopStatus, progressFacts } from '../bench/words';

const atWork = (label: string): OwnStatus => ({ status: 'running', label });
const isMissing = (e: unknown) => e instanceof ApiError && (e.status === 404 || e.status === 501);
const failedOf = (r: { stale: unknown; error: unknown }) => (r.stale !== undefined && !isMissing(r.stale)) || (r.error !== undefined && !isMissing(r.error));
const joinNames = (xs: string[]) => (xs.length <= 1 ? (xs[0] ?? '') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);

interface Item {
  id: string;
  kind: string;
  state?: OwnStatus;
  name: string;
  detail: string;
  refreshNote?: string;
  path: string;
}

interface BenchWork {
  entries: BenchEntry[];
  loops: BenchLoop[];
  entriesFailed: boolean;
  loopsFailed: boolean;
}

function settleList<T>(res: PromiseSettledResult<T[]>, prior: T[] | undefined): [T[], boolean] {
  if (res.status === 'fulfilled') return [res.value, false];
  return isMissing(res.reason) ? [[], false] : [prior ?? [], true];
}

export default function AlsoRunning(props: { system: SystemInfo | undefined }) {
  const jobs = new Resource((s) => (hasFeature(props.system, LABEL_FEATURE) ? hub.api.labelJobs(s) : Promise.resolve([])), { poll: 5000 });
  const benches = new Resource((s) => (hasFeature(props.system, BENCH_FEATURE) ? hub.api.benches(s) : Promise.resolve([])), { poll: 5000 });
  const instances = new Resource((s) => (hasCloud(props.system) ? hub.api.cloudInstances(s) : Promise.resolve([] as CloudInstance[])), { poll: 5000 });

  const activeIds = computed(() => (benches.data ?? []).filter((b) => b.active).map((b) => b.id).join(' '));
  const work: Resource<Map<string, BenchWork>> = new Resource<Map<string, BenchWork>>(
    async (s): Promise<Map<string, BenchWork>> => {
      const ids = activeIds.get().split(' ').filter(Boolean);
      if (!ids.length) return new Map();
      const prev = untrack(() => work.data);
      const lists = await Promise.all(ids.map((id) => Promise.allSettled([hub.api.benchEntries(id, s), hub.api.benchLoops(id, s)])));
      if (s.aborted) throw abortError();
      return new Map(
        ids.map((id, idx) => {
          const prior = prev?.get(id);
          const [entries, entriesFailed] = settleList(lists[idx]![0], prior?.entries);
          const [loops, loopsFailed] = settleList(lists[idx]![1], prior?.loops);
          return [id, { entries, loops, entriesFailed, loopsFailed }];
        }),
      );
    },
    { poll: 5000 },
  );

  const benchDetail = (w: BenchWork | undefined, e: BenchEntry | undefined, loops: BenchLoop[], listFailed: boolean) => {
    if (e) {
      const p = progressFacts(e);
      const detail = `${e.name} · ${e.status === 'running' && p.pct ? p.pct : p.where}`;
      const refreshNote = w?.entriesFailed || listFailed ? 'Refresh failed' : w?.loopsFailed && !loops.length ? 'Could not refresh loops' : undefined;
      return { detail, refreshNote };
    }
    if (w?.entriesFailed && w?.loopsFailed && !loops.length) return { detail: '', refreshNote: 'Could not refresh benchmark activity' };
    if (w?.entriesFailed) return { detail: '', refreshNote: 'Could not refresh benchmark entries' };
    if (w?.loopsFailed && !loops.length) return { detail: '', refreshNote: 'Could not refresh benchmark loops' };
    return { detail: 'An entry or a loop is running', refreshNote: listFailed ? 'Refresh failed' : undefined };
  };

  const items = computed<Item[]>(() => {
    const [instFail, jobsFail, benchFail] = [failedOf(instances), failedOf(jobs), failedOf(benches)];
    return [
      ...(instances.data ?? [])
        .filter((i) => i.status === 'terminating' && i.error)
        .map((i) => ({
          id: i.id,
          kind: 'Cloud',
          state: { status: 'failed' as const, label: 'Cloud' },
          name: i.name,
          detail: 'Termination not confirmed: it may still be billed',
          refreshNote: instFail ? 'Refresh failed' : undefined,
          path: '/settings?section=cloud',
        })),
      ...(jobs.data ?? [])
        .filter((j) => j.status !== 'idle')
        .map((j) => ({
          id: j.id,
          kind: 'Labeling',
          name: j.name,
          detail: j.run && !j.run.finished ? `${num(j.run.done)} of ${count(j.run.total, 'image')}` : `${num(j.counts.labeled)} of ${count(j.counts.images, 'image')} labeled`,
          refreshNote: jobsFail ? 'Refresh failed' : undefined,
          path: `/datasets/label/${j.id}`,
        })),
      ...(benches.data ?? [])
        .filter((b) => b.active)
        .flatMap((b) => {
          const w = work.data?.get(b.id);
          const entries = w?.entries ?? [];
          const entry = entries.find((x) => x.status === 'running' || x.status === 'stopping') ?? entries.find((x) => x.status === 'queued');
          const loops = (w?.loops ?? []).filter((l) => l.status === 'running' || l.status === 'stopping');
          const showBench = !!entry || !loops.length || !!w?.entriesFailed;
          const loopFail = !!w?.loopsFailed || benchFail;
          return [
            ...(showBench ? [{ id: b.id, kind: 'Benchmark', name: b.name, ...benchDetail(w, entry, loops, benchFail), path: `/benchmarks/${b.id}` }] : []),
            ...loops.map((l) => ({
              id: l.id,
              kind: 'Loop',
              name: l.name,
              detail: `${loopStatus(l).label} · ${b.name}`,
              refreshNote: loopFail ? 'Refresh failed' : undefined,
              path: `/benchmarks/${b.id}/loops/${l.id}`,
            })),
          ];
        }),
    ];
  });

  const hiddenStale = computed(() => {
    if (hub.offline) return [] as string[];
    const list = items.get();
    return [
      failedOf(instances) && !list.some((i) => i.kind === 'Cloud') ? 'cloud instances' : '',
      failedOf(jobs) && !list.some((i) => i.kind === 'Labeling') ? 'labeling jobs' : '',
      failedOf(benches) && !list.some((i) => i.kind === 'Benchmark' || i.kind === 'Loop') ? 'benchmarks' : '',
    ].filter(Boolean);
  });

  return (
    <>
      {items.get().length || hiddenStale.get().length ? (
        <section class="activity" aria-label="Also running">
          {items.get().length ? (
            <ul>
              <For each={items.get()} key={(i) => i.id}>
                {(i) => (
                  <li>
                    <a href={href(i().path)}>
                      <StatusBadge plain state={i().state ?? atWork(i().kind)} />{' '}
                      <span class="name truncate">{i().name}</span>{' '}
                      <span class="detail-cell">
                        {i().detail ? <span class="detail num truncate" title={i().detail}>{i().detail}</span> : null}
                        {i().refreshNote ? <span class="refresh-note" data-fact data-refresh-failed="true">{i().refreshNote}</span> : null}
                      </span>{' '}
                      <ArrowRight size={14} strokeWidth={1.75} />
                    </a>
                  </li>
                )}
              </For>
            </ul>
          ) : null}
          {hiddenStale.get().length ? (
            <p class="stale-notice" data-fact data-refresh-failed="true">Could not refresh {joinNames(hiddenStale.get())}</p>
          ) : null}
        </section>
      ) : null}
    </>
  );
}

css`
  .activity { background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); padding: var(--space-1); }
  a { display: grid; grid-template-columns: 112px fit-content(45%) minmax(0, 1fr) auto; align-items: center; gap: var(--space-3); min-height: var(--size-row); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); color: var(--text-tertiary); transition: background-color var(--dur-fast) var(--ease-standard); }
  a:hover { background: var(--bg-hover); }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .detail-cell { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-1) var(--space-2); min-width: 0; }
  .detail { font-size: var(--type-sm-size); flex: 0 1 auto; min-width: 0; max-width: 100%; }
  .refresh-note { font-size: var(--type-sm-size); color: var(--text-secondary); flex-shrink: 0; white-space: normal; max-width: 100%; }
  .stale-notice { margin: 0; padding: var(--space-2) var(--space-3); font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 767px) {
    a { grid-template-columns: 104px minmax(0, 1fr) auto; row-gap: 0; }
    .detail-cell { grid-column: 2; grid-row: 2; }
  }
`;
