// World Training Runs tab: runs table with W×H/memory/latent/cloud badges, live SSE Run Detail, and New world run dialog.
import Activity from '$icons/activity';
import CircleStop from '$icons/circle-stop';
import Cloud from '$icons/cloud';
import Play from '$icons/play';
import Plus from '$icons/plus';
import Trash2 from '$icons/trash-2';
import { computed, css, effect, For, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type {
  SystemInfo, WorldDataset, WorldEpoch, WorldModel, WorldRun, WorldSample, WorldStep,
} from '$lib/api/types';
import { deviceName, pct } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import Panel from '$lib/ui/Panel';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import NewWorldRunDialog from './NewWorldRunDialog';
import WorldRunDetail, { type ResolvedWorldSample, type WorldPlaygroundTarget } from './WorldRunDetail';
import { formatPsnr, formatWorldSize } from './worldCanvas';

export interface RunsTabProps {
  runs: WorldRun[];
  datasets: WorldDataset[];
  models: WorldModel[];
  system: SystemInfo | undefined;
  loading: boolean;
  error: unknown;
  onRefresh: () => void;
  onOpenPlayground: (target: WorldPlaygroundTarget) => void;
}

const ACTIVE_STATUS = new Set(['queued', 'running', 'stopping']);
const TERMINAL_STATUS = new Set(['completed', 'failed', 'stopped']);

function mergeSteps(existing: WorldStep[], incoming: WorldStep[]): WorldStep[] {
  const byStep = new Map<number, WorldStep>();
  for (const s of incoming) byStep.set(s.step, s);
  for (const s of existing) byStep.set(s.step, s);
  return [...byStep.values()].sort((a, b) => a.step - b.step);
}

function mergeEpochs(existing: WorldEpoch[], incoming: WorldEpoch[]): WorldEpoch[] {
  const byEpoch = new Map<number, WorldEpoch>();
  for (const e of incoming) byEpoch.set(e.epoch, e);
  for (const e of existing) byEpoch.set(e.epoch, e);
  return [...byEpoch.values()].sort((a, b) => a.epoch - b.epoch);
}

function mergeSamples(existing: ResolvedWorldSample[], incoming: ResolvedWorldSample[]): ResolvedWorldSample[] {
  const byId = new Map<string, ResolvedWorldSample>();
  for (const s of incoming) byId.set(s.sample.sample_id, s);
  for (const s of existing) byId.set(s.sample.sample_id, s);
  return [...byId.values()]
    .sort((a, b) => b.sample.epoch - a.sample.epoch || a.sample.sample_id.localeCompare(b.sample.sample_id))
    .slice(0, 4);
}

function mergeRunSnapshot(cur: WorldRun | null, incoming: WorldRun): WorldRun {
  if (!cur || cur.id !== incoming.id) return incoming;
  const best = (incoming.best?.val_psnr_1step ?? -Infinity) > (cur.best?.val_psnr_1step ?? -Infinity) ? incoming.best : cur.best;
  const authoritative = incoming.epoch >= cur.epoch;
  return {
    ...incoming,
    step: Math.max(incoming.step, cur.step),
    epoch: Math.max(incoming.epoch, cur.epoch),
    best,
    status: TERMINAL_STATUS.has(cur.status) && !TERMINAL_STATUS.has(incoming.status) ? cur.status : incoming.status,
    error: incoming.error ?? cur.error,
    model_id: incoming.model_id ?? cur.model_id,
    cloud: incoming.cloud ?? cur.cloud,
    has_checkpoint: authoritative ? Boolean(incoming.has_checkpoint) : Boolean(incoming.has_checkpoint || cur.has_checkpoint),
    has_best: authoritative ? Boolean(incoming.has_best) : Boolean(incoming.has_best || cur.has_best),
  };
}

export default function RunsTab(props: RunsTabProps) {
  const selectedId = signal<string | null>(null);
  const liveRun = signal<WorldRun | null>(null);
  const steps = signal<WorldStep[]>([]);
  const epochs = signal<WorldEpoch[]>([]);
  const samples = signal<ResolvedWorldSample[]>([]);
  const detailErr = signal<unknown>(null);
  const createOpen = signal(false);

  // Auto-select first run (without clobbering a freshly created run before list refresh finishes)
  effect(() => {
    const cur = untrack(() => selectedId.get());
    const live = untrack(() => liveRun.get());
    if (props.runs.length) {
      if (!cur || (!props.runs.some((r) => r.id === cur) && live?.id !== cur)) {
        selectedId.set(props.runs[0]!.id);
      }
    } else if (cur && live?.id !== cur) {
      selectedId.set(null);
    }
  });

  // Sync fresh list snapshots into liveRun without regressing live SSE progress
  effect(() => {
    const id = selectedId.get();
    if (!id) return;
    const fromList = props.runs.find((r) => r.id === id);
    if (!fromList) return;
    untrack(() => {
      liveRun.set((cur) => mergeRunSnapshot(cur, fromList));
    });
  });

  // Subscribe to selected run SSE BEFORE fetching history/samples, and merge + re-sync on reconnect
  effect(() => {
    const id = selectedId.get();
    steps.set([]);
    epochs.set([]);
    samples.set([]);
    detailErr.set(null);
    if (!id) {
      liveRun.set(null);
      return;
    }
    const fromProps = untrack(() => props.runs.find((r) => r.id === id) ?? null);
    const curLive = untrack(() => liveRun.get());
    const base = fromProps ?? (curLive?.id === id ? curLive : null);
    liveRun.set(base);
    let closed = false;
    let fetchCtrl: AbortController | null = null;
    const api = hub.api;

    const loadSamples = async (list: WorldSample[], sig: AbortSignal) => {
      const resolved = await Promise.all(list.map(async (s) => ({
        sample: s,
        src: await api.worldFrameUrl(s.filmstrip_url),
      })));
      if (!closed && !sig.aborted) {
        samples.set((prev) => mergeSamples(prev, resolved));
      }
    };

    const syncRun = (includeStatus: boolean) => {
      fetchCtrl?.abort();
      const ctrl = new AbortController();
      fetchCtrl = ctrl;
      const sig = ctrl.signal;
      void Promise.all([
        api.worldRunMetrics(id, sig),
        api.worldRunSamples(id, sig).catch(() => ({ epoch: 0, samples: [] as WorldSample[] })),
        includeStatus ? api.worldRun(id, sig).catch(() => null) : Promise.resolve<WorldRun | null>(null),
      ]).then(
        ([metrics, samp, fetchedRun]) => {
          if (closed || sig.aborted) return;
          detailErr.set(null);
          steps.set((prev) => mergeSteps(prev, metrics.steps));
          epochs.set((prev) => mergeEpochs(prev, metrics.epochs));
          void loadSamples(samp.samples, sig);
          if (fetchedRun) {
            const prev = liveRun.peek();
            const becameTerminal = TERMINAL_STATUS.has(fetchedRun.status) && prev?.status !== fetchedRun.status;
            const gainedModel = !!fetchedRun.model_id && prev?.model_id !== fetchedRun.model_id;
            liveRun.set((cur) => mergeRunSnapshot(cur, fetchedRun));
            if (becameTerminal || gainedModel) props.onRefresh();
          }
        },
        (e) => {
          if (!closed && !sig.aborted) detailErr.set(e);
        },
      );
    };

    let syncedAfterOpen = false;
    const unsub = api.worldRunEvents(id, {
      status: (ev) => {
        if (closed) return;
        const prevStatus = liveRun.peek()?.status;
        liveRun.set((cur) => (cur ? {
          ...cur,
          status: ev.status,
          error: ev.error,
          ...(ev.epochs ? { epochs: ev.epochs } : {}),
          ...(ev.steps_per_epoch ? { steps_per_epoch: ev.steps_per_epoch } : {}),
        } : cur));
        if (!syncedAfterOpen) {
          syncedAfterOpen = true;
          syncRun(false);
        }
        if (TERMINAL_STATUS.has(ev.status) && prevStatus !== ev.status) {
          props.onRefresh();
        }
      },
      step: (s) => {
        if (closed) return;
        steps.set((prev) => mergeSteps([s], prev));
        liveRun.set((cur) => (cur ? { ...cur, step: Math.max(cur.step, s.step), epoch: Math.max(cur.epoch, s.epoch), eta_s: s.eta_s } : cur));
      },
      epoch: (ep) => {
        if (closed) return;
        epochs.set((prev) => mergeEpochs([ep], prev));
        liveRun.set((cur) => {
          if (!cur) return cur;
          const isCloud = Boolean(cur.cloud || cur.config.compute);
          const prevBest = cur.best?.val_psnr_1step ?? -Infinity;
          const improved = ep.val_psnr_1step !== null && ep.val_psnr_1step > prevBest;
          const nextBest = improved
            ? { epoch: ep.epoch, val_psnr_1step: ep.val_psnr_1step, val_ssim_1step: ep.val_ssim_1step, acs_acc: ep.acs_acc }
            : cur.best;
          return {
            ...cur,
            epoch: Math.max(cur.epoch, ep.epoch),
            best: nextBest,
            has_checkpoint: isCloud ? Boolean(cur.has_checkpoint) : true,
            has_best: isCloud ? Boolean(cur.has_best) : Boolean(cur.has_best || improved || nextBest),
          };
        });
      },
      sample: (s) => {
        if (closed) return;
        void api.worldFrameUrl(s.filmstrip_url).then((src) => {
          if (!closed) samples.set((prev) => mergeSamples([{ sample: s, src }], prev));
        }, () => {});
      },
      cloud: (c) => {
        if (closed) return;
        liveRun.set((cur) => (cur ? { ...cur, cloud: c } : cur));
      },
      reconnect: () => {
        if (!closed) syncRun(true);
      },
    });

    syncRun(!base);

    onCleanup(() => {
      closed = true;
      fetchCtrl?.abort();
      unsub();
    });
  });

  const activeRun = computed(() => liveRun.get() ?? props.runs.find((r) => r.id === selectedId.get()) ?? null);

  function openRunInPlayground(r: WorldRun) {
    if (r.has_best || r.has_checkpoint) {
      props.onOpenPlayground({ kind: 'run', runId: r.id, checkpoint: r.has_best ? 'best' : 'last' });
    } else if (r.model_id) {
      props.onOpenPlayground({ kind: 'model', modelId: r.model_id });
    }
  }

  async function stopRun(r: WorldRun) {
    // page-level: table row action
    try {
      await hub.api.stopWorldRun(r.id);
      props.onRefresh();
      toast.info(`Stopped world run ${r.name}.`);
    } catch (err) {
      toast.error(err, 'Could not stop run');
    }
  }

  async function removeRun(r: WorldRun) {
    // page-level: table row action
    try {
      await hub.api.deleteWorldRun(r.id);
      if (selectedId.peek() === r.id) { liveRun.set(null); selectedId.set(null); }
      props.onRefresh();
      toast.info(`Deleted world run ${r.name}.`);
    } catch (err) {
      toast.error(err, 'Could not delete run');
    }
  }

  return (
    <div class="world-runs" data-world-tab="runs">
      <Panel
        title="Training runs"
        meta={!props.datasets.length && !props.loading ? 'Add a dataset first' : undefined}
        pad="none"
        actions={() => (
          <Button
            variant="primary"
            size="sm"
            icon={Plus}
            disabled={props.datasets.length === 0}
            onclick={() => createOpen.set(true)}
          >
            New world run
          </Button>
        )}
      >
        <div>
          <table class="table" aria-label="World training runs">
            {props.runs.length > 0 ? (
              <thead>
                <tr>
                  <th>Name</th>
                  <th class="hide-sm" style:width="92px">Status</th>
                  <th class="hide-md" style:width="180px">Architecture</th>
                  <th class="hide-md" style:width="124px">Dataset</th>
                  <th class="r hide-sm" style:width="88px">Epoch</th>
                  <th class="r hide-sm" style:width="98px">Best PSNR</th>
                  <th class="r hide-lg" style:width="84px">ACS</th>
                  <th class="hide-lg" style:width="156px">Device</th>
                  <th class="r" style:width="76px">Actions</th>
                </tr>
              </thead>
            ) : null}
            <tbody>
              {props.error && !props.runs.length ? (
                <TableState cols={9}><ErrorState error={props.error} title="Could not load world runs" retry={props.onRefresh} /></TableState>
              ) : props.loading && !props.runs.length ? (
                <TableState cols={9}><p role="status">Loading runs…</p></TableState>
              ) : props.runs.length === 0 ? (
                <TableState cols={9}>
                  <EmptyState
                    icon={Activity}
                    title="No world runs yet"
                    description={props.datasets.length ? "Start training to follow loss, validation metrics and predicted frames." : "Generate an episode dataset in Datasets before starting a run."}
                    actions={props.datasets.length > 0 ? () => <Button icon={Plus} onclick={() => createOpen.set(true)}>New world run</Button> : undefined}
                  />
                </TableState>
              ) : (
                <For each={props.runs} key={(r) => r.id}>
                  {(r) => {
                    const playable = () => Boolean(r().has_best || r().has_checkpoint || r().model_id);
                    const isCloud = () => Boolean(r().cloud || r().config.compute);
                    const mem = () => r().config.memory_channels ?? 0;
                    return (
                      <tr
                        class="link"
                        class:on={selectedId.get() === r().id}
                        tabindex={0}
                        aria-selected={selectedId.get() === r().id}
                        onclick={() => selectedId.set(r().id)}
                        onkeydown={(e) => {
                          if (e.target !== e.currentTarget) return;
                          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectedId.set(r().id); }
                        }}
                      >
                        <td>
                          <div class="name-cell">
                            <span class="name">{r().name}</span>
                            <span class="sub phone-progress">
                              <StatusBadge plain run={r()} />
                              <span>{`Epoch ${r().epoch} / ${r().epochs}`}</span>
                            </span>
                            <div class="row-badges hide-sm">
                              {mem() > 0 ? <Badge>{`mem ${mem()}ch`}</Badge> : null}
                              {r().config.vae_id ? <Badge tone="accent">Latent</Badge> : null}
                              {isCloud() ? <Badge tone="info"><Cloud size={11} strokeWidth={1.75} aria-hidden="true" /><span>Cloud</span></Badge> : null}
                            </div>
                          </div>
                        </td>
                        <td class="hide-sm"><StatusBadge plain run={r()} /></td>
                        <td class="hide-md">
                          <span class="arch-size">
                            <Ident value={r().config.arch} />
                            <span class="num muted">{formatWorldSize(r().config.width, r().config.height, r().config.imgsz)}</span>
                          </span>
                        </td>
                        <td class="hide-md muted wrap">{r().dataset_name ?? r().config.dataset_id}</td>
                        <td class="r num hide-sm">{`${r().epoch} / ${r().epochs}`}</td>
                        <td class="r num hide-sm">{formatPsnr(r().best?.val_psnr_1step)}</td>
                        <td class="r num hide-lg">{r().best ? pct(r().best!.acs_acc, 1) : '—'}</td>
                        <td class="hide-lg muted wrap">{deviceName(r().device)}</td>
                        <td class="r" onclick={(e) => e.stopPropagation()}>
                          <div class="row-acts">
                            {playable() ? (
                              <Button
                                size="sm"
                                variant="ghost"
                                icon={Play}
                                aria-label={`Test ${r().name} in Playground`}
                                title="Test in Playground"
                                onclick={() => openRunInPlayground(r())}
                              />
                            ) : null}
                            {ACTIVE_STATUS.has(r().status) ? (
                              <Button size="sm" variant="ghost" icon={CircleStop} aria-label={`Stop ${r().name}`} onclick={() => void stopRun(r())} />
                            ) : (
                              <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${r().name}`} onclick={() => void removeRun(r())} />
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
        </div>
      </Panel>

      {activeRun.get() ? (
        <WorldRunDetail
          run={activeRun.get()!}
          steps={steps.get()}
          epochs={epochs.get()}
          samples={samples.get()}
          error={detailErr.get()}
          onOpenPlayground={props.onOpenPlayground}
        />
      ) : null}

      <NewWorldRunDialog
        open={createOpen.get()}
        onOpenChange={(next) => createOpen.set(next)}
        datasets={props.datasets}
        models={props.models}
        system={props.system}
        onCreated={(created) => {
          liveRun.set(created);
          selectedId.set(created.id);
          props.onRefresh();
          toast.success(`Started world run ${created.name}.`);
        }}
      />
    </div>
  );
}

css`
  .world-runs { display: flex; flex-direction: column; gap: var(--space-4); }
  .table td:first-child, .table .wrap { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .table .phone-progress { display: none; }
  .name-cell { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; min-width: 0; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); min-width: 0; overflow-wrap: anywhere; }
  .row-badges { display: inline-flex; align-items: center; gap: var(--space-1); flex-wrap: wrap; }
  .arch-size { display: inline-flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .row-acts { display: inline-flex; align-items: center; gap: var(--space-1); justify-content: flex-end; }
  @media (max-width: 767px) {
    .row-badges { display: none; }
    .name-cell { gap: var(--space-1); }
    .table .phone-progress { display: flex; align-items: baseline; flex-wrap: wrap; gap: var(--space-2); width: 100%; }
    .table :is(th, td) { padding-inline: var(--space-2); }
  }
`;
