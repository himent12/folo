// Overview live training hero (`LiveRunCard`), its machine-meters footer (`MachineFoot`), and non-training activity (`AlsoRunning`).
import ArrowRight from '$icons/arrow-right';
import Clock from '$icons/clock';
import Gauge from '$icons/gauge';
import Repeat from '$icons/repeat';
import Target from '$icons/target';
import { bindable, computed, css, effect, For, MediaQuery, untrack } from 'fw';
import { asOf, lastKnown, Now } from '$lib/api/freshness';
import { ApiError, hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { ETA_PENDING, etaSettled, progressText, runProgress, trainingSeconds, workerSilent } from '$lib/api/progress';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { abortError } from '$lib/api/share';
import type { BenchEntry, BenchLoop, CloudInstance, Dataset, Run, SystemInfo } from '$lib/api/types';
import { BENCH_FEATURE } from '$lib/bench/rules';
import ChartSkeleton from '$lib/charts/ChartSkeleton';
import { UNIT_ZOOM_NOTE, unitZoomed } from '$lib/charts/domain';
import LineChart from '$lib/charts/LineChart';
import { cloudGpu, hasCloud } from '$lib/cloud';
import { media } from '$lib/design/tokens';
import { runEvalSource, scoresTitle } from '$lib/evaluated';
import { axisMetric, bytes, count, deviceName, duration, eta, metric, num, pct } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Progress from '$lib/ui/Progress';
import Skeleton from '$lib/ui/Skeleton';
import Stat from '$lib/ui/Stat';
import StatusBadge, { statusWord, type OwnStatus } from '$lib/ui/StatusBadge';
import { loopStatus, progressFacts } from '../bench/words';
import ChartRange from '../run/ChartRange';
import { RunModel } from '../run/runModel';
import { runGpu, starting, STARTING } from './newDatasets';

export interface LiveRunCardProps {
  run: Run;
  dataset?: Dataset | null;
  datasetName?: string | null;
  lost?: number | null;
  system?: Resource<SystemInfo>;
  onended?: (run: Run) => void;
}

const SIDE_CHART_H = 194;
const atWork = (label: string): OwnStatus => ({ status: 'running', label });
const isMissing = (e: unknown) => e instanceof ApiError && (e.status === 404 || e.status === 501);
const failedOf = (r: { stale: unknown; error: unknown }) => (r.stale !== undefined && !isMissing(r.stale)) || (r.error !== undefined && !isMissing(r.error));
const joinNames = (xs: string[]) => (xs.length <= 1 ? (xs[0] ?? '') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);

function Meter(props: { label: string; value?: number | null; text?: string; aria: string; tone?: 'neutral' | 'warning' }) {
  return (
    <span class="meter">
      <span class="m-label">{props.label}</span>
      {props.value != null ? (
        <>
          <span class="m-bar"><Progress value={props.value} size="sm" tone={props.tone ?? 'neutral'} label={props.aria} /></span>
          <span class="m-val num">{props.text}</span>
        </>
      ) : null}
    </span>
  );
}

function LocalMachineFoot(props: { run: Run; system?: Resource<SystemInfo> }) {
  const sys = new Resource((s) => hub.api.system(s), { poll: 2000, startFrom: () => props.system });
  const info = computed(() => (sys.stale === undefined ? sys.data : undefined));
  const gpu = computed(() => (info.get() ? runGpu(props.run, info.get()!.gpus) : null));
  const mem = computed(() => {
    const m = info.get()?.memory;
    return m && m.total_bytes > 0 ? { frac: m.used_bytes / m.total_bytes, text: `${bytes(m.used_bytes, prefs.units)} / ${bytes(m.total_bytes, prefs.units)}` } : null;
  });

  return (
    <>
      {info.get() ? (
        <footer class="foot" aria-label="Machine">
          {gpu.get() ? (
            <Meter
              label={`GPU · ${bytes(gpu.get()!.memory_bytes, prefs.units)}`}
              value={gpu.get()!.util}
              text={gpu.get()!.util !== null ? `${pct(gpu.get()!.util, 0)} load` : undefined}
              aria="GPU load"
              tone={(gpu.get()!.util ?? 0) > 0.95 ? 'warning' : 'neutral'}
            />
          ) : null}
          <Meter label={`CPU · ${info.get()!.cpu.threads} threads`} value={info.get()!.cpu.util} text={pct(info.get()!.cpu.util, 0)} aria="CPU load" />
          {mem.get() ? <Meter label="Memory" value={mem.get()!.frac} text={mem.get()!.text} aria="Memory in use" /> : null}
        </footer>
      ) : null}
    </>
  );
}

/** Live panel footer showing live GPU (only the run's own adapter), CPU, and memory meters for local runs. */
export function MachineFoot(props: { run: Run; system?: Resource<SystemInfo> }) {
  return <>{props.run.cloud ? null : <LocalMachineFoot run={props.run} system={props.system} />}</>;
}

interface ActivityItem { id: string; kind: string; state?: OwnStatus; name: string; detail: string; refreshNote?: string; path: string; }
interface BenchWork { entries: BenchEntry[]; loops: BenchLoop[]; entriesFailed: boolean; loopsFailed: boolean; }

const settleList = <T,>(res: PromiseSettledResult<T[]>, prior: T[] | undefined): [T[], boolean] =>
  res.status === 'fulfilled' ? [res.value, false] : isMissing(res.reason) ? [[], false] : [prior ?? [], true];

/** Active non-training server work shown under Overview's Training card: cloud termination warnings, labeling, benchmarks, and loops. */
export function AlsoRunning(props: { system: SystemInfo | undefined }) {
  const jobs = new Resource((s) => (hasFeature(props.system, LABEL_FEATURE) ? hub.api.labelJobs(s) : Promise.resolve([])), { poll: 5000 });
  const benches = new Resource((s) => (hasFeature(props.system, BENCH_FEATURE) ? hub.api.benches(s) : Promise.resolve([])), { poll: 5000 });
  const instances = new Resource((s) => (hasCloud(props.system) ? hub.api.cloudInstances(s) : Promise.resolve([] as CloudInstance[])), { poll: 5000 });

  const activeIds = computed(() => (benches.data ?? []).filter((b) => b.active).map((b) => b.id).join(' '));
  const work: Resource<Map<string, BenchWork>> = new Resource<Map<string, BenchWork>>(
    async (s) => {
      const ids = activeIds.get().split(' ').filter(Boolean);
      if (!ids.length) return new Map();
      const prev = untrack(() => work.data);
      const lists = await Promise.all(ids.map((id) => Promise.allSettled([hub.api.benchEntries(id, s), hub.api.benchLoops(id, s)])));
      if (s.aborted) throw abortError();
      return new Map(ids.map((id, idx) => {
        const prior = prev?.get(id);
        const [entries, entriesFailed] = settleList(lists[idx]![0], prior?.entries);
        const [loops, loopsFailed] = settleList(lists[idx]![1], prior?.loops);
        return [id, { entries, loops, entriesFailed, loopsFailed }];
      }));
    },
    { poll: 5000 },
  );

  const benchDetail = (w: BenchWork | undefined, e: BenchEntry | undefined, loops: BenchLoop[], listFailed: boolean) => {
    if (e) {
      const p = progressFacts(e);
      return {
        detail: `${e.name} · ${e.status === 'running' && p.pct ? p.pct : p.where}`,
        refreshNote: w?.entriesFailed || listFailed ? 'Refresh failed' : w?.loopsFailed && !loops.length ? 'Could not refresh loops' : undefined,
      };
    }
    if (w?.entriesFailed && w?.loopsFailed && !loops.length) return { detail: '', refreshNote: 'Could not refresh benchmark activity' };
    if (w?.entriesFailed) return { detail: '', refreshNote: 'Could not refresh benchmark entries' };
    if (w?.loopsFailed && !loops.length) return { detail: '', refreshNote: 'Could not refresh benchmark loops' };
    return { detail: 'An entry or a loop is running', refreshNote: listFailed ? 'Refresh failed' : undefined };
  };

  const items = computed<ActivityItem[]>(() => {
    const [instFail, jobsFail, benchFail] = [failedOf(instances), failedOf(jobs), failedOf(benches)];
    return [
      ...(instances.data ?? []).filter((i) => i.status === 'terminating' && i.error).map((i) => ({
        id: i.id, kind: 'Cloud', state: { status: 'failed' as const, label: 'Cloud' }, name: i.name,
        detail: 'Termination not confirmed: it may still be billed', refreshNote: instFail ? 'Refresh failed' : undefined, path: '/settings?section=cloud',
      })),
      ...(jobs.data ?? []).filter((j) => j.status !== 'idle').map((j) => ({
        id: j.id, kind: 'Labeling', name: j.name,
        detail: j.run && !j.run.finished ? `${num(j.run.done)} of ${count(j.run.total, 'image')}` : `${num(j.counts.labeled)} of ${count(j.counts.images, 'image')} labeled`,
        refreshNote: jobsFail ? 'Refresh failed' : undefined, path: `/datasets/label/${j.id}`,
      })),
      ...(benches.data ?? []).filter((b) => b.active).flatMap((b) => {
        const w = work.data?.get(b.id);
        const entries = w?.entries ?? [];
        const entry = entries.find((x) => x.status === 'running' || x.status === 'stopping') ?? entries.find((x) => x.status === 'queued');
        const loops = (w?.loops ?? []).filter((l) => l.status === 'running' || l.status === 'stopping');
        const loopFail = !!w?.loopsFailed || benchFail;
        return [
          ...(entry || !loops.length || w?.entriesFailed ? [{ id: b.id, kind: 'Benchmark', name: b.name, ...benchDetail(w, entry, loops, benchFail), path: `/benchmarks/${b.id}` }] : []),
          ...loops.map((l) => ({ id: l.id, kind: 'Loop', name: l.name, detail: `${loopStatus(l).label} · ${b.name}`, refreshNote: loopFail ? 'Refresh failed' : undefined, path: `/benchmarks/${b.id}/loops/${l.id}` })),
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
            <ul class:grouped={items.get().length > 1 && items.get().length <= 3}>
              <For each={items.get()} key={(i) => i.id}>
                {(i) => (
                  <li class:warning={i().kind === 'Cloud'}>
                    <a href={href(i().path)}>
                      <StatusBadge plain state={i().state ?? atWork(i().kind)} />{' '}
                      <span class="name truncate" title={i().name}>{i().name}</span>{' '}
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
          {hiddenStale.get().length ? <p class="stale-notice" data-fact data-refresh-failed="true">Could not refresh {joinNames(hiddenStale.get())}</p> : null}
        </section>
      ) : null}
    </>
  );
}

/** Live training panel for Overview's hero slot. */
export default function LiveRunCard(props: LiveRunCardProps) {
  const lost = bindable(props, 'lost', null);
  const scores = computed(() => (props.dataset === undefined ? null : scoresTitle(runEvalSource(props.dataset))));

  let lastProp = props.run;
  const propRun = computed(() => (props.run ? (lastProp = props.run) : lastProp));
  const runId = computed(() => propRun.get().id);
  const live = new LiveRun(() => runId.get(), {
    logs: false,
    onEnded: (r, terminal) => props.onended?.(r ?? { ...propRun.get(), status: terminal.status, error: terminal.error, queue_position: null }),
  });
  const run = computed(() => live.run ?? propRun.get());
  effect(() => lost.set(live.lost));
  const now = new Now(() => live.lost !== null);
  const silent = () => workerSilent(run.get());
  const quiet = () => live.lost !== null || silent();
  const heldLabel = (word: string) => silent() ? 'Worker not answering' : live.lost !== null ? lastKnown(word, live.lost, now.current) : undefined;

  const model = new RunModel({
    get run() { return run.get(); }, steps: live.stepsLog, epochs: live.epochsLog,
    get version() { return live.version; }, get lost() { return live.lost; },
  });
  // Fit the dashboard chart to the points available. The run detail still opens on the full schedule.
  model.horizon.set('observed');
  const phoneQuery = new MediaQuery(media.phone, false);
  const sideQuery = new MediaQuery(media.desktop, false);
  const kpiSize = computed(() => sideQuery.current ? 'lg' : 'md');
  const chartH = computed(() => (phoneQuery.current ? 186 : sideQuery.current ? SIDE_CHART_H : 246));
  const fit = model.unitFit(() => model.mapSeries.get(), () => chartH.get());
  const zoomed = computed(() => unitZoomed(fit.get()));
  const series = computed(() => (quiet() ? model.mapSeries.get().map((s) => ({ ...s, end: undefined })) : model.mapSeries.get()));
  const progress = computed(() => runProgress(run.get()));
  const latest = computed(() => model.lastEpoch.get()?.epoch);

  const r = () => run.get();
  const timeLeft = computed(() => (!etaSettled(r()) || r().eta_s === null ? '—' : quiet() ? `~${eta(r().eta_s!)}` : eta(r().eta_s!)));
  const timeCap = computed(() => {
    if (silent()) return 'Awaiting worker';
    if (!etaSettled(r())) return ETA_PENDING;
    if (live.lost !== null) return `as of ${asOf(live.lost, now.current)}`;
    const e = trainingSeconds(r());
    return e !== null ? `${duration(e)} elapsed` : '';
  });

  return (
    <section class="card" aria-labelledby="live-title">
      <header>
        <h2 id="live-title" class="truncate"><a href={href(`/runs/${r().id}`)}>{r().name}</a></h2>
        {starting(r()) ? (
          <StatusBadge state={STARTING} lastKnown={heldLabel(STARTING.label)} />
        ) : (
          <StatusBadge run={r()} lastKnown={heldLabel(statusWord(r()))} />
        )}
        <span class="meta">
          <Meta line>
            {props.datasetName === undefined ? <span>&#8203;<Skeleton inline w="72px" h="10px" /></span> : props.datasetName ? <span>{props.datasetName}</span> : null}
            <Ident value={r().config.arch} />
            <span class="num">{r().config.imgsz} px</span>
            <span class="num">batch {r().config.batch}</span>
            {r().cloud ? <span>{cloudGpu({ device: r().device, config: r().config, cloud: r().cloud! })}</span> : r().device ? <span>{deviceName(r().device)}</span> : null}
          </Meta>
        </span>
        <span class="cta"><Button size="md" iconRight={ArrowRight} href={href(`/runs/${r().id}`)}>Open run</Button></span>
        <div class="rail" class:quiet={quiet()} role="progressbar" aria-label="Training progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(progress.get() * 100 + 1e-9)}>
          <div class="fill" style:transform={`scaleX(${progress.get()})`}></div>
        </div>
      </header>
      <div class="body">
        <div class="kpis">
          <KpiStrip flush label="Training summary">
            <div class="tile"><Stat label="Epoch" size={kpiSize.get()} icon={phoneQuery.current ? undefined : Repeat} value={num(r().epoch)} unit={`/ ${r().epochs}`} sub={`${progressText(r())} complete`} /></div>
            <div class="tile">
              <Stat
                label="mAP50-95 · latest" size={kpiSize.get()} icon={phoneQuery.current ? undefined : Target}
                value={metric(model.lastEpoch.get()?.val.map50_95)}
                sub={r().best ? (r().best!.map50_95 === 0 ? 'no detections yet' : `best ${metric(r().best!.map50_95)} @ ${r().best!.epoch}`) : 'after the first epoch'}
                loading={live.loading}
              />
            </div>
            <div class="tile">
              <Stat
                label={quiet() ? 'Last throughput' : 'Throughput'} size={kpiSize.get()} icon={phoneQuery.current ? undefined : Gauge}
                value={num(model.lastStep.get()?.imgs_per_s, 0)}
                unit="img/s"
                sub={model.ips.get().avg !== null ? `avg ${num(model.ips.get().avg, 0)}` : 'after the first step'}
                loading={live.loading}
              />
            </div>
            <div class="tile"><Stat label="Time left" size={kpiSize.get()} icon={phoneQuery.current ? undefined : Clock} value={timeLeft.get()} sub={timeCap.get()} /></div>
          </KpiStrip>
        </div>
        <div class="chart">
          <div class="chart-head">
            <h3 class="chart-title">{scores.get() ? scores.get() : <Skeleton inline w="72px" h="12px" />} mAP <span class="faint">by epoch</span></h3>
            {model.live.get() ? <ChartRange model={model} /> : null}
          </div>
          <div class="chart-body">
            {live.loading ? (
              <ChartSkeleton height={chartH.get()} />
            ) : (
              <LineChart
                series={series.get()}
                height={chartH.get()}
                xDomain={model.xDomain.get()}
                xInteger
                band
                future={model.future.get()}
                yDomain={fit.get()?.domain ?? [0, 1]}
                yTickValues={fit.get()?.ticks}
                yDecimals={fit.get()?.decimals}
                yLabel={zoomed.get() ? UNIT_ZOOM_NOTE : undefined}
                valueFormat={(v) => axisMetric(v, fit.get()?.domain[1])}
                xTitle={(x) => `Epoch ${Math.round(x)}`}
                curve="monotone"
                markers={model.best.get()}
                legendBest={phoneQuery.current ? undefined : model.bestLegend(fit.get()?.domain[1])}
                endDots
                legendNote={phoneQuery.current ? undefined : latest.get() ? `Latest · ep ${latest.get()}` : 'Latest'}
                label={`${scores.get() ?? 'Evaluation'} mAP by epoch`}
                empty="Waiting for the first validation…"
              />
            )}
          </div>
        </div>
      </div>
      <MachineFoot run={r()} system={props.system} />
    </section>
  );
}

css`
  /* LiveRunCard */
  .card { position: relative; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; }
  header { position: relative; display: flex; align-items: center; gap: var(--space-3); height: 56px; padding: 0 var(--space-4) 0 var(--space-5); }
  h2 { flex: 0 1 auto; min-width: 80px; font-size: var(--type-lg-size); line-height: var(--type-lg-line); letter-spacing: var(--type-lg-tracking); }
  h2 a:hover { text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 4px; }
  .meta { flex: 1 1 0; min-width: 0; overflow: hidden; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .cta { flex: none; }
  .rail { position: absolute; left: 0; right: 0; bottom: 0; height: 4px; background: var(--bg-active); overflow: hidden; }
  .rail .fill { position: absolute; inset: 0; transform-origin: left; background: var(--accent-line); transition: transform var(--dur-slow) var(--ease-standard); }
  .rail.quiet .fill { background: var(--text-tertiary); }
  .body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); }
  .kpis { --kpi-columns: repeat(2, minmax(0, 1fr)); display: grid; min-width: 0; border-right: 1px solid var(--line-subtle); }
  .tile { display: grid; align-items: center; min-width: 0; }
  @media (min-width: 1280px) {
    .tile { padding: var(--space-5); }
    .tile :global(.stat) { gap: var(--space-2); }
  }
  .chart { min-width: 0; display: flex; flex-direction: column; }
  .chart-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2); min-height: 48px; padding: var(--space-2) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .chart-title { font-size: var(--type-md-size); line-height: var(--type-md-line); letter-spacing: var(--type-md-tracking); }
  .chart-title .faint { margin-left: var(--space-1); font-size: var(--type-sm-size); letter-spacing: 0; font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .chart-body { flex: 1; padding: var(--space-4); }
  /* MachineFoot */
  .foot { display: flex; align-items: center; gap: var(--space-8); min-height: 44px; padding: var(--space-2) var(--space-5); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); overflow: hidden; white-space: nowrap; }
  .meter { flex: 1 1 auto; display: inline-flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .m-label { color: var(--text-tertiary); min-width: 0; }
  .m-bar { flex: 1; min-width: 48px; }
  .m-val { color: var(--text-primary); }
  /* AlsoRunning */
  .activity { container-type: inline-size; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); padding: var(--space-1); }
  .activity a { display: grid; grid-template-columns: 112px fit-content(45%) minmax(0, 1fr) auto; align-items: center; gap: var(--space-3); min-height: var(--size-row); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); color: var(--text-tertiary); transition: background-color var(--dur-fast) var(--ease-standard); }
  .activity li { min-width: 0; }
  .warning .detail { white-space: normal; color: var(--danger-text); }
  @container (min-width: 864px) {
    .grouped { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); }
    .grouped li + li { border-left: 1px solid var(--line-default); }
    .grouped a { height: 100%; grid-template-columns: minmax(0, 1fr) auto; gap: var(--space-1) var(--space-2); padding: var(--space-3) var(--space-4); font-size: var(--type-sm-size); }
    .grouped .name { grid-area: 2 / 1 / 3 / -1; font-size: var(--type-md-size); font-weight: var(--weight-semibold); }
    .grouped .detail-cell { grid-area: 3 / 1 / 4 / -1; color: var(--text-secondary); }
    .grouped :global(a > svg) { grid-area: 1 / 2; }
  }
  .activity a:hover { background: var(--bg-hover); }
  .activity .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .detail-cell { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-1) var(--space-2); min-width: 0; }
  .detail { font-size: var(--type-sm-size); flex: 0 1 auto; min-width: 0; max-width: 100%; }
  .refresh-note { font-size: var(--type-sm-size); color: var(--text-secondary); flex-shrink: 0; white-space: normal; max-width: 100%; }
  .stale-notice { margin: 0; padding: var(--space-2) var(--space-3); font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 1279px) {
    .body { grid-template-columns: minmax(0, 1fr); }
    .kpis { --kpi-columns: repeat(4, minmax(0, 1fr)); border-right: 0; border-bottom: 1px solid var(--line-subtle); }
    .foot { flex-wrap: wrap; height: auto; min-height: 36px; gap: var(--space-1) var(--space-5); padding: var(--space-2) var(--space-4); white-space: normal; }
    .meter { flex-basis: auto; white-space: nowrap; }
  }
  @media (max-width: 1023px) {
    header { flex-wrap: wrap; height: auto; min-height: 48px; padding: var(--space-2) var(--space-2) var(--space-2) var(--space-4); gap: var(--space-1) var(--space-3); }
    .meta { order: 3; flex-basis: 100%; }
    .cta { margin-left: auto; }
  }
  @media (max-width: 767px) {
    header { padding: var(--space-2) var(--space-1) var(--space-2) var(--space-3); gap: var(--space-1) var(--space-2); }
    .kpis { --kpi-columns: repeat(2, minmax(0, 1fr)); }
    .chart-body { padding: var(--space-3); }
    .foot { gap: var(--space-1) var(--space-4); padding: var(--space-2) var(--space-3); }
    .meter { flex: 0 1 auto; }
    .chart-head { padding: var(--space-2) var(--space-3); }
    .chart-title .faint { display: none; }
    .m-bar { display: none; }
    .activity a { grid-template-columns: 104px minmax(0, 1fr) auto; row-gap: 0; }
    .detail-cell { grid-column: 2; grid-row: 2; }
  }
`;
