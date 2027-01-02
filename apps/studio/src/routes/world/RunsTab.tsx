// World Training Runs tab: runs table with W×H/memory/latent/cloud badges, live SSE Run Detail, and New world run dialog.
import Activity from '$icons/activity';
import CircleStop from '$icons/circle-stop';
import Cloud from '$icons/cloud';
import Play from '$icons/play';
import Plus from '$icons/plus';
import Trash2 from '$icons/trash-2';
import { bindable, computed, css, effect, For, Index, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { isActiveRunStatus } from '$lib/api/progress';
import type { SystemInfo, WorldCheckpointKind, WorldDataset, WorldEpoch, WorldModel, WorldRun, WorldSample, WorldStep } from '$lib/api/types';
import LineChart, { type Series } from '$lib/charts/LineChart';
import { phaseLabel } from '$lib/cloud';
import { deviceName, num, pct } from '$lib/format';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Stat from '$lib/ui/Stat';
import StatusBadge from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import HorizonTable, { WorldCaps, WorldTableEmpty } from './HorizonTable';
import NewWorldRunDialog from './NewWorldRunDialog';
import {
  autoSelectFirst, CHECKPOINT_OPTIONS, formatPsnr, formatSteps, formatWorldSize, openWorldRunPlayground,
  removeWorldItem, ROLLOUT_METRIC_OPTIONS, rolloutPoints, rowSelectKey, solverLabel, type WorldPlaygroundTarget,
} from './worldCanvas';

interface RunsTabProps {
  createOpen?: boolean; setupAction?: JSX.Element; runs: WorldRun[]; datasets: WorldDataset[]; models: WorldModel[];
  system: SystemInfo | undefined; loading: boolean; error: unknown; onRefresh: () => void; onOpenPlayground: (target: WorldPlaygroundTarget) => void;
}
interface ResolvedWorldSample { sample: WorldSample; src: string; }

const TERMINAL_STATUS = new Set(['completed', 'failed', 'stopped']);
const CANONICAL_HORIZONS = [1, 4, 8, 16] as const;
const HORIZON_COLORS = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)'];

const mergeBy = <T, K>(a: T[], b: T[], key: (x: T) => K, cmp: (x: T, y: T) => number): T[] => {
  const m = new Map<K, T>();
  for (const x of b) m.set(key(x), x);
  for (const x of a) m.set(key(x), x);
  return [...m.values()].sort(cmp);
};
const mergeSteps = (a: WorldStep[], b: WorldStep[]) => mergeBy(a, b, (x) => x.step, (x, y) => x.step - y.step);
const mergeEpochs = (a: WorldEpoch[], b: WorldEpoch[]) => mergeBy(a, b, (x) => x.epoch, (x, y) => x.epoch - y.epoch);
const mergeSamples = (a: ResolvedWorldSample[], b: ResolvedWorldSample[]) =>
  mergeBy(a, b, (x) => x.sample.sample_id, (x, y) => y.sample.epoch - x.sample.epoch || x.sample.sample_id.localeCompare(y.sample.sample_id)).slice(0, 4);

function mergeRunSnapshot(cur: WorldRun | null, inc: WorldRun): WorldRun {
  if (!cur || cur.id !== inc.id) return inc;
  const auth = inc.epoch >= cur.epoch;
  return {
    ...inc, step: Math.max(inc.step, cur.step), epoch: Math.max(inc.epoch, cur.epoch),
    best: (inc.best?.val_psnr_1step ?? -Infinity) > (cur.best?.val_psnr_1step ?? -Infinity) ? inc.best : cur.best,
    status: TERMINAL_STATUS.has(cur.status) && !TERMINAL_STATUS.has(inc.status) ? cur.status : inc.status,
    error: inc.error ?? cur.error, model_id: inc.model_id ?? cur.model_id, cloud: inc.cloud ?? cur.cloud,
    has_checkpoint: auth ? Boolean(inc.has_checkpoint) : Boolean(inc.has_checkpoint || cur.has_checkpoint),
    has_best: auth ? Boolean(inc.has_best) : Boolean(inc.has_best || cur.has_best),
  };
}

function WorldRunDetail(props: {
  run: WorldRun; steps: WorldStep[]; epochs: WorldEpoch[]; samples: ResolvedWorldSample[];
  error: unknown; onRetry?: () => void; onOpenPlayground: (target: WorldPlaygroundTarget) => void;
}) {
  const rolloutMetric = signal<'psnr' | 'ssim'>('psnr'), checkpoint = signal<WorldCheckpointKind>('best');
  let lastRunId: string | null = null;
  effect(() => {
    const r = props.run;
    untrack(() => {
      if (r.id !== lastRunId) { lastRunId = r.id; checkpoint.set(r.has_best ? 'best' : 'last'); return; }
      if (r.has_best && !r.has_checkpoint) checkpoint.set('best');
      else if (!r.has_best && r.has_checkpoint) checkpoint.set('last');
      else if (r.has_best && r.has_checkpoint && checkpoint.get() !== 'best' && checkpoint.get() !== 'last') checkpoint.set('best');
    });
  });

  const evalEpochs = computed(() => { const m = props.epochs.filter((e) => e.rollout.length > 0); return m.length ? m : props.epochs; });
  const latestEpoch = computed(() => evalEpochs.get().at(-1) ?? null);
  const canPlay = computed(() => Boolean(props.run.has_best || props.run.has_checkpoint || props.run.model_id));
  const lossSeries = computed<Series[]>(() => [
    { id: 'total', label: 'Total', color: 'var(--chart-1)', fill: true, points: props.steps.map((s) => ({ x: s.step, y: s.loss.total })) },
    { id: 'flow', label: 'Flow', color: 'var(--chart-2)', dashed: true, points: props.steps.map((s) => ({ x: s.step, y: s.loss.flow })) },
  ]);
  const rolloutHorizons = computed<number[]>(() => {
    const seen = new Set(props.epochs.flatMap((ep) => ep.rollout.map((h) => h.horizon)));
    const canonical = CANONICAL_HORIZONS.filter((h) => seen.has(h));
    return canonical.length ? [...canonical] : [...seen].sort((a, b) => a - b).slice(0, 4);
  });
  const rolloutSeries = computed<Series[]>(() => {
    const metric = rolloutMetric.get();
    return rolloutHorizons.get().map((horizon, idx) => ({
      id: `h${horizon}`, label: `${horizon}-step`, color: HORIZON_COLORS[idx % HORIZON_COLORS.length]!, fill: idx === 0, dashed: idx >= 2,
      points: rolloutPoints(props.epochs, (ep) => ep.epoch, (ep) => ep.rollout.find((h) => h.horizon === horizon)?.[metric]),
    }));
  });
  const ssimDomain = computed<[number, number]>(() => {
    let min = 0;
    for (const s of rolloutSeries.get()) for (const p of s.points) if (p.y < min) min = p.y;
    return min < 0 ? [Math.max(-1, Math.floor(min * 10) / 10), 1] : [0, 1];
  });
  const acsSeries = computed<Series[]>(() => [
    { id: 'acs_acc', label: 'ACS accuracy', color: 'var(--chart-3)', fill: true, points: evalEpochs.get().map((e) => ({ x: e.epoch, y: e.acs_acc * 100 })) },
  ]);

  return (
    <div class="run-detail" data-world-run-detail>
      <Panel pad="none">
        <div class="detail-head">
          <div class="head-left">
            <h2 class="detail-name">{props.run.name}</h2>
            <StatusBadge run={props.run} /><Ident value={props.run.config.arch} />
            <Badge>{formatWorldSize(props.run.config.width, props.run.config.height, props.run.config.imgsz)}</Badge>
            <WorldCaps mem={props.run.config.memory_channels} latent={Boolean(props.run.config.vae_id)} />
            {(props.run.config.bptt_steps ?? 1) > 1 ? <Badge>{`BPTT ${props.run.config.bptt_steps}`}</Badge> : null}
            <span class="sampler">{`${solverLabel(props.run.config.solver)} · ${formatSteps(props.run.config.denoise_steps)}`}</span>
            {props.run.cloud || props.run.config.compute ? (
              <Badge tone="info"><Cloud size={12} strokeWidth={1.75} aria-hidden="true" /><span>{props.run.cloud ? `Cloud · ${props.run.cloud.offer.gpu} · ${phaseLabel(props.run.cloud.phase)}` : 'Cloud'}</span></Badge>
            ) : null}
          </div>
          {canPlay.get() ? (
            <div class="play-acts" data-world-run-playground>
              {props.run.has_best && props.run.has_checkpoint ? <Segmented<WorldCheckpointKind> label="Checkpoint for Playground" size="sm" value={checkpoint.get()} onchange={(v) => checkpoint.set(v)} options={CHECKPOINT_OPTIONS} /> : null}
              <Button size="sm" icon={Play} onclick={() => openWorldRunPlayground(props.run, props.onOpenPlayground, checkpoint.peek())}>Test in Playground</Button>
            </div>
          ) : null}
        </div>
        <div class="metrics">
          <KpiStrip flush label="Selected world run metrics">
            <Stat label="Epoch" value={`${props.run.epoch} / ${props.run.epochs}`} sub={`Step ${num(props.run.step)}`} />
            <Stat label="Best 1-step PSNR" value={formatPsnr(props.run.best?.val_psnr_1step)} sub={props.run.best ? `Epoch ${props.run.best.epoch}` : undefined} />
            <Stat label="1-step SSIM" value={props.run.best ? num(props.run.best.val_ssim_1step, 3) : '—'} sub={props.run.best ? 'At best epoch' : undefined} />
            <Stat label="ACS accuracy" value={props.run.best ? pct(props.run.best.acs_acc, 1) : '—'} sub={props.run.best ? 'At best epoch' : undefined} />
          </KpiStrip>
        </div>
      </Panel>

      {props.run.error ? <ErrorState compact error={props.run.error} title="Training error" /> : null}
      {props.error ? <ErrorState compact error={props.error} title="Could not load run metrics" retry={props.onRetry} /> : null}

      <div class="charts-grid">
        <Panel title="Training loss" meta="by step"><LineChart label="World training loss by step" series={lossSeries.get()} height={200} xInteger /></Panel>
        <Panel title="Rollout horizon decay" meta="by epoch" actions={() => <Segmented label="Rollout decay metric" size="sm" value={rolloutMetric.get()} onchange={(v) => rolloutMetric.set(v)} options={ROLLOUT_METRIC_OPTIONS} />}>
          <LineChart label={rolloutMetric.get() === 'psnr' ? 'Per-horizon rollout PSNR decay by epoch' : 'Per-horizon rollout SSIM decay by epoch'}
            series={rolloutSeries.get()} height={200} xInteger yDomain={rolloutMetric.get() === 'ssim' ? ssimDomain.get() : undefined}
            yFormat={rolloutMetric.get() === 'psnr' ? (v) => `${v.toFixed(1)} dB` : (v) => v.toFixed(2)} />
        </Panel>
        <Panel title="Action sensitivity (ACS)" meta="by epoch">
          <LineChart label="Action-conditioning sensitivity accuracy over epochs" series={acsSeries.get()}
            legendNote={latestEpoch.get() ? `Divergence ${num(latestEpoch.get()!.acs_div, 3)}` : undefined}
            valueFormat={(v) => `${num(v, 1)}%`} height={180} xInteger yDomain={[0, 100]} yFormat={(v) => `${Math.round(v)}%`} />
        </Panel>
        <Panel title="Rollout metrics" meta={latestEpoch.get() ? `Epoch ${latestEpoch.get()!.epoch}` : undefined} pad="none">
          <HorizonTable label="Autoregressive rollout horizon decay" rows={latestEpoch.get()?.rollout ?? []} />
        </Panel>
      </div>

      <Panel title="Rollout samples" meta={props.samples.length ? `epoch ${props.samples[0]!.sample.epoch}` : undefined}>
        {props.samples.length ? (
          <div class="sample-list">
            <p class="sample-key">Ground truth above, prediction below. PSNR in dB per step.</p>
            <For each={props.samples} key={(it) => it.sample.sample_id}>{(it) => (
              <div class="sample-card">
                <div class="sample-head"><Meta><Ident kind="id" value={it().sample.episode_id} /><span>{`From frame ${it().sample.start_frame}`}</span><span>{formatSteps(it().sample.horizon)}</span></Meta></div>
                <img class="filmstrip" src={it().src} alt={`Rollout filmstrip ${it().sample.sample_id}`} />
                <div class="psnr-row num" aria-label="PSNR per step in dB">
                  <Index each={it().sample.psnr_per_step}>{(v, i) => <span title={`Step ${i + 1} PSNR`}>{v() === null ? '—' : v()!.toFixed(1)}</span>}</Index>
                </div>
              </div>
            )}</For>
          </div>
        ) : <p class="muted-note">Rollout filmstrips appear after validation epochs.</p>}
      </Panel>
    </div>
  );
}

export default function RunsTab(props: RunsTabProps) {
  const selectedId = signal<string | null>(null), liveRun = signal<WorldRun | null>(null);
  const steps = signal<WorldStep[]>([]), epochs = signal<WorldEpoch[]>([]), samples = signal<ResolvedWorldSample[]>([]), detailErr = signal<unknown>(null);
  const createOpen = bindable(props, 'createOpen', false);
  let retryActiveRun: (() => void) | null = null;

  autoSelectFirst(() => props.runs, selectedId, (id) => untrack(() => liveRun.get()?.id === id));
  effect(() => {
    const id = selectedId.get(), fromList = id ? props.runs.find((r) => r.id === id) : undefined;
    if (fromList) untrack(() => liveRun.set((cur) => mergeRunSnapshot(cur, fromList)));
  });

  effect(() => {
    const id = selectedId.get();
    steps.set([]); epochs.set([]); samples.set([]); detailErr.set(null);
    if (!id) { liveRun.set(null); return; }
    const base = untrack(() => props.runs.find((r) => r.id === id) ?? (liveRun.get()?.id === id ? liveRun.get() : null));
    liveRun.set(base);
    let closed = false, fetchCtrl: AbortController | null = null, syncedAfterOpen = false;
    const api = hub.api;

    const loadSamples = async (list: WorldSample[], sig: AbortSignal) => {
      const resolved = await Promise.all(list.map(async (sample) => ({ sample, src: await api.worldFrameUrl(sample.filmstrip_url) })));
      if (!closed && !sig.aborted) samples.set((prev) => mergeSamples(prev, resolved));
    };
    const syncRun = (includeStatus: boolean) => {
      fetchCtrl?.abort();
      const ctrl = (fetchCtrl = new AbortController()), sig = ctrl.signal;
      void Promise.all([
        api.worldRunMetrics(id, sig),
        api.worldRunSamples(id, sig).catch(() => ({ epoch: 0, samples: [] as WorldSample[] })),
        includeStatus ? api.worldRun(id, sig).catch(() => null) : Promise.resolve<WorldRun | null>(null),
      ]).then(([metrics, samp, fetchedRun]) => {
        if (closed || sig.aborted) return;
        detailErr.set(null); steps.set((prev) => mergeSteps(prev, metrics.steps)); epochs.set((prev) => mergeEpochs(prev, metrics.epochs));
        void loadSamples(samp.samples, sig);
        if (fetchedRun) {
          const prev = liveRun.peek();
          const refresh = (TERMINAL_STATUS.has(fetchedRun.status) && prev?.status !== fetchedRun.status) || (!!fetchedRun.model_id && prev?.model_id !== fetchedRun.model_id);
          liveRun.set((cur) => mergeRunSnapshot(cur, fetchedRun));
          if (refresh) props.onRefresh();
        }
      }, (e) => { if (!closed && !sig.aborted) detailErr.set(e); });
    };

    const unsub = api.worldRunEvents(id, {
      status: (ev) => {
        if (closed) return;
        const prevStatus = liveRun.peek()?.status;
        liveRun.set((cur) => (cur ? { ...cur, status: ev.status, error: ev.error, ...(ev.epochs ? { epochs: ev.epochs } : {}), ...(ev.steps_per_epoch ? { steps_per_epoch: ev.steps_per_epoch } : {}) } : cur));
        if (!syncedAfterOpen) { syncedAfterOpen = true; syncRun(!liveRun.peek()); }
        if (TERMINAL_STATUS.has(ev.status) && prevStatus !== ev.status) props.onRefresh();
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
          const improved = ep.val_psnr_1step !== null && ep.val_psnr_1step > (cur.best?.val_psnr_1step ?? -Infinity);
          const best = improved ? { epoch: ep.epoch, val_psnr_1step: ep.val_psnr_1step, val_ssim_1step: ep.val_ssim_1step, acs_acc: ep.acs_acc } : cur.best;
          return { ...cur, epoch: Math.max(cur.epoch, ep.epoch), best, has_checkpoint: isCloud ? Boolean(cur.has_checkpoint) : true, has_best: isCloud ? Boolean(cur.has_best) : Boolean(cur.has_best || improved || best) };
        });
      },
      sample: (s) => { if (!closed) void api.worldFrameUrl(s.filmstrip_url).then((src) => { if (!closed) samples.set((prev) => mergeSamples([{ sample: s, src }], prev)); }, () => {}); },
      cloud: (c) => { if (!closed) liveRun.set((cur) => (cur ? { ...cur, cloud: c } : cur)); },
      reconnect: () => { if (!closed) syncRun(true); },
    });
    const retryThisRun = () => { if (!closed) { detailErr.set(null); syncRun(true); } };
    retryActiveRun = retryThisRun;
    syncRun(!base);
    onCleanup(() => { closed = true; if (retryActiveRun === retryThisRun) retryActiveRun = null; fetchCtrl?.abort(); unsub(); });
  });

  const activeRun = computed(() => liveRun.get() ?? props.runs.find((r) => r.id === selectedId.get()) ?? null);
  async function stopRun(r: WorldRun) {
    try { await hub.api.stopWorldRun(r.id); props.onRefresh(); toast.info(`Stopped world run ${r.name}.`); }
    catch (err) { toast.error(err, 'Could not stop run'); }
  }
  const removeRun = (r: WorldRun) =>
    removeWorldItem(() => hub.api.deleteWorldRun(r.id), r.id, selectedId, props.onRefresh, `Deleted world run ${r.name}.`, 'Could not delete run', () => liveRun.set(null));

  return (
    <div class="world-runs" data-world-tab="runs">
      <Panel title="Training runs" meta={!props.datasets.length && !props.loading ? 'Add a dataset first' : undefined} pad="none" actions={() => <Button variant="primary" size="sm" icon={Plus} disabled={props.datasets.length === 0} onclick={() => createOpen.set(true)}>New world run</Button>}>
        <div>
          <table class="table" aria-label="World training runs">
            {props.runs.length > 0 ? (
              <thead><tr>
                <th>Name</th><th class="hide-sm" style:width="92px">Status</th><th class="hide-md" style:width="180px">Architecture</th>
                <th class="hide-md" style:width="124px">Dataset</th><th class="r hide-sm" style:width="88px">Epoch</th>
                <th class="r hide-sm" style:width="98px">Best PSNR</th><th class="r hide-lg" style:width="84px">ACS</th>
                <th class="hide-lg" style:width="156px">Device</th><th class="r" style:width="76px">Actions</th>
              </tr></thead>
            ) : null}
            <tbody>
              {!props.runs.length ? (
                <WorldTableEmpty cols={9} error={props.error} loading={props.loading} errorTitle="Could not load world runs" loadingText="Loading runs…" onRefresh={props.onRefresh} icon={Activity} emptyTitle="No world runs yet"
                  emptyDescription={props.datasets.length ? 'Start training to follow loss, validation metrics and predicted frames.' : 'Generate an episode dataset in Datasets before starting a run.'} actions={props.setupAction} />
              ) : (
                <For each={props.runs} key={(r) => r.id}>{(r) => {
                  const playable = () => Boolean(r().has_best || r().has_checkpoint || r().model_id), isCloud = () => Boolean(r().cloud || r().config.compute);
                  return (
                    <tr class="link" class:on={selectedId.get() === r().id} tabindex={0} aria-selected={selectedId.get() === r().id} onclick={() => selectedId.set(r().id)} onkeydown={(e) => rowSelectKey(e, () => selectedId.set(r().id))}>
                      <td>
                        <div class="name-cell">
                          <span class="name">{r().name}</span>
                          <span class="sub phone-progress"><StatusBadge plain run={r()} /><span>{`Epoch ${r().epoch} / ${r().epochs}`}</span></span>
                          <div class="row-badges hide-sm"><WorldCaps mem={r().config.memory_channels} latent={Boolean(r().config.vae_id)} />{isCloud() ? <Badge tone="info"><Cloud size={11} strokeWidth={1.75} aria-hidden="true" /><span>Cloud</span></Badge> : null}</div>
                        </div>
                      </td>
                      <td class="hide-sm"><StatusBadge plain run={r()} /></td>
                      <td class="hide-md"><span class="arch-size"><Ident value={r().config.arch} /><span class="num muted">{formatWorldSize(r().config.width, r().config.height, r().config.imgsz)}</span></span></td>
                      <td class="hide-md muted wrap">{r().dataset_name ?? r().config.dataset_id}</td>
                      <td class="r num hide-sm">{`${r().epoch} / ${r().epochs}`}</td>
                      <td class="r num hide-sm">{formatPsnr(r().best?.val_psnr_1step)}</td>
                      <td class="r num hide-lg">{r().best ? pct(r().best!.acs_acc, 1) : '—'}</td>
                      <td class="hide-lg muted wrap">{deviceName(r().device)}</td>
                      <td class="r" onclick={(e) => e.stopPropagation()}>
                        <div class="row-acts">
                          {playable() ? <Button size="sm" variant="ghost" icon={Play} aria-label={`Test ${r().name} in Playground`} title="Test in Playground" onclick={() => openWorldRunPlayground(r(), props.onOpenPlayground)} /> : null}
                          {isActiveRunStatus(r().status)
                            ? <Button size="sm" variant="ghost" icon={CircleStop} aria-label={`Stop ${r().name}`} onclick={() => void stopRun(r())} />
                            : <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${r().name}`} onclick={() => void removeRun(r())} />}
                        </div>
                      </td>
                    </tr>
                  );
                }}</For>
              )}
            </tbody>
          </table>
        </div>
      </Panel>
      {activeRun.get() ? <WorldRunDetail run={activeRun.get()!} steps={steps.get()} epochs={epochs.get()} samples={samples.get()} error={detailErr.get()} onRetry={() => retryActiveRun?.()} onOpenPlayground={props.onOpenPlayground} /> : null}
      <NewWorldRunDialog open={createOpen.get()} onOpenChange={(next) => createOpen.set(next)} datasets={props.datasets} models={props.models} system={props.system}
        onCreated={(created) => { liveRun.set(created); selectedId.set(created.id); props.onRefresh(); toast.success(`Started world run ${created.name}.`); }} />
    </div>
  );
}

css`
  .world-runs, .run-detail { display: flex; flex-direction: column; gap: var(--space-4); }
  .table td:first-child, .table .wrap { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .table .phone-progress { display: none; }
  .name-cell, .head-left, .play-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; min-width: 0; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); min-width: 0; overflow-wrap: anywhere; }
  .row-badges, .arch-size, .row-acts { display: inline-flex; align-items: center; gap: var(--space-1); flex-wrap: wrap; }
  .arch-size { gap: var(--space-2); }
  .row-acts { justify-content: flex-end; }
  .detail-head { padding: var(--space-4); display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
  .metrics { --kpi-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line-subtle); border-radius: 0 0 var(--radius-lg) var(--radius-lg); overflow: hidden; }
  .head-left :global(.badge) { white-space: normal; height: auto; min-height: 20px; overflow-wrap: anywhere; }
  .detail-name { font-size: var(--type-lg-size); overflow-wrap: anywhere; font-weight: var(--weight-semibold); color: var(--text-primary); }
  .charts-grid, .sample-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .sample-list { grid-template-columns: repeat(auto-fit, minmax(min(100%, 400px), 1fr)); }
  .sample-key { grid-column: 1 / -1; }
  .sample-card { display: flex; flex-direction: column; gap: var(--space-2); min-width: 0; }
  .sample-head, .sample-key, .sampler { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .filmstrip { width: 100%; height: auto; image-rendering: pixelated; border-radius: var(--radius-xs); border: 1px solid var(--line-default); }
  .psnr-row { display: flex; flex-wrap: wrap; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .psnr-row span { flex: 1 1 36px; text-align: center; }
  .muted-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  @media (max-width: 1023px) { .charts-grid { grid-template-columns: minmax(0, 1fr); } }
  @media (max-width: 767px) {
    .row-badges { display: none; }
    .name-cell { gap: var(--space-1); }
    .table .phone-progress { display: flex; align-items: baseline; flex-wrap: wrap; gap: var(--space-2); width: 100%; }
    .table :is(th, td), .metrics :global(.stat) { padding-inline: var(--space-2); }
    .metrics { --kpi-columns: repeat(2, minmax(0, 1fr)); }
    .metrics :global(.value) { font-size: var(--type-xl-size); white-space: normal; height: auto; overflow-wrap: anywhere; }
    .play-acts { width: 100%; justify-content: space-between; }
  }
`;
