// Overview's live run as one panel: header with progress rail, four KPI tiles, validation chart, and machine foot.
import ArrowRight from '$icons/arrow-right';
import { bindable, computed, css, effect, MediaQuery } from 'fw';
import { asOf, lastKnown, Now } from '$lib/api/freshness';
import { LiveRun } from '$lib/api/live';
import { ETA_PENDING, etaSettled, progressText, runProgress, trainingSeconds } from '$lib/api/progress';
import type { Resource } from '$lib/api/resource';
import type { Dataset, Run, SystemInfo } from '$lib/api/types';
import ChartSkeleton from '$lib/charts/ChartSkeleton';
import { UNIT_ZOOM_NOTE, unitZoomed } from '$lib/charts/domain';
import LineChart from '$lib/charts/LineChart';
import { cloudGpu } from '$lib/cloud';
import { media } from '$lib/design/tokens';
import { runEvalSource, scoresTitle } from '$lib/evaluated';
import { axisMetric, deviceName, duration, eta, metric, num } from '$lib/format';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Skeleton from '$lib/ui/Skeleton';
import Stat from '$lib/ui/Stat';
import StatusBadge, { statusWord } from '$lib/ui/StatusBadge';
import { RunModel } from '../run/runModel';
import { starting, STARTING } from './helpers';
import MachineFoot from './MachineFoot';

export interface LiveRunCardProps {
  run: Run;
  dataset?: Dataset | null;
  /** Dataset display name: undefined while loading (skeleton), null to omit. */
  datasetName?: string | null;
  lost?: number | null;
  /** Page's system resource reused by MachineFoot. */
  system?: Resource<SystemInfo>;
  /** Called once when this card's live stream reports a terminal status. */
  onended?: (run: Run) => void;
}

const SIDE_CHART_H = 166;

/** Live training panel for Overview's hero slot. */
export default function LiveRunCard(props: LiveRunCardProps) {
  const lost = bindable(props, 'lost', null);
  const scores = computed(() => (props.dataset === undefined ? null : scoresTitle(runEvalSource(props.dataset))));

  // Latch last defined prop so teardown computations never read `.id` off undefined.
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
  const quiet = () => live.lost !== null;

  const model = new RunModel({
    get run() { return run.get(); },
    steps: live.stepsLog,
    epochs: live.epochsLog,
    get version() { return live.version; },
  });

  const phoneQuery = new MediaQuery(media.phone, false);
  const sideQuery = new MediaQuery(media.desktop, false);
  const chartH = computed(() => (phoneQuery.current ? 186 : sideQuery.current ? SIDE_CHART_H : 246));
  const fit = model.unitFit(() => model.mapSeries.get(), () => chartH.get());
  const zoomed = computed(() => unitZoomed(fit.get()));
  const series = computed(() => (quiet() ? model.mapSeries.get().map((s) => ({ ...s, end: undefined })) : model.mapSeries.get()));
  const progress = computed(() => runProgress(run.get()));
  const latest = computed(() => model.lastEpoch.get()?.epoch);

  const r = () => run.get();
  const timeLeft = computed(() => (!etaSettled(r()) || r().eta_s === null ? '—' : quiet() ? `~${eta(r().eta_s!)}` : eta(r().eta_s!)));
  const timeCap = computed(() => {
    if (!etaSettled(r())) return ETA_PENDING;
    if (quiet()) return `as of ${asOf(live.lost!, now.current)}`;
    const e = trainingSeconds(r());
    return e !== null ? `${duration(e)} elapsed` : '';
  });

  return (
    <section class="card" aria-labelledby="live-title">
      <header>
        <h2 id="live-title" class="truncate"><a href={href(`/runs/${r().id}`)}>{r().name}</a></h2>
        {starting(r()) ? (
          <StatusBadge state={STARTING} lastKnown={quiet() ? lastKnown(STARTING.label, live.lost!, now.current) : undefined} />
        ) : (
          <StatusBadge run={r()} lastKnown={quiet() ? lastKnown(statusWord(r()), live.lost!, now.current) : undefined} />
        )}
        <span class="meta">
          <Meta line>
            {props.datasetName === undefined ? <span>&#8203;<Skeleton inline w="72px" h="10px" /></span> : props.datasetName ? <span>{props.datasetName}</span> : null}
            <Ident value={r().config.arch} />
            <span class="num">{r().config.imgsz} px</span>
            <span class="num">batch {r().config.batch}</span>
            {r().cloud ? <span>{cloudGpu({ device: r().device, cloud: r().cloud! })}</span> : r().device ? <span>{deviceName(r().device)}</span> : null}
          </Meta>
        </span>
        <span class="cta">
          <Button size="sm" variant="ghost" iconRight={ArrowRight} href={href(`/runs/${r().id}`)}>Open run</Button>
        </span>
        <div class="rail" class:quiet={quiet()} role="progressbar" aria-label="Training progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(progress.get() * 100 + 1e-9)}>
          <div class="fill" style:transform={`scaleX(${progress.get()})`}></div>
        </div>
      </header>
      <div class="body">
        <div class="kpis">
          <KpiStrip flush label="Training summary">
            <div class="tile"><Stat label="Epoch" value={num(r().epoch)} unit={`/ ${r().epochs}`} sub={`${progressText(r())} complete`} /></div>
            <div class="tile">
              <Stat
                label="mAP50-95 · latest"
                value={metric(model.lastEpoch.get()?.val.map50_95)}
                sub={r().best ? (r().best!.map50_95 === 0 ? 'no detections yet' : `best ${metric(r().best!.map50_95)} @ ${r().best!.epoch}`) : 'after the first epoch'}
                loading={live.loading}
              />
            </div>
            <div class="tile">
              <Stat
                label="Throughput"
                value={num(model.lastStep.get()?.imgs_per_s, 0)}
                unit="img/s"
                sub={model.ips.get().avg !== null ? `avg ${num(model.ips.get().avg, 0)}` : 'after the first step'}
                loading={live.loading}
              />
            </div>
            <div class="tile"><Stat label="Time left" value={timeLeft.get()} sub={timeCap.get()} /></div>
          </KpiStrip>
        </div>
        <div class="chart">
          <div class="chart-head">
            <h3 class="chart-title">{scores.get() ? scores.get() : <Skeleton inline w="72px" h="12px" />} mAP <span class="faint">by epoch</span></h3>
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
  .card { position: relative; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; }
  header { position: relative; display: flex; align-items: center; gap: var(--space-3); height: 48px; padding: 0 var(--space-2) 0 var(--space-4); }
  h2 { flex: 0 1 auto; min-width: 80px; font-size: var(--type-lg-size); line-height: var(--type-lg-line); letter-spacing: var(--type-lg-tracking); }
  h2 a:hover { text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 4px; }
  .meta { flex: 1 1 0; min-width: 0; overflow: hidden; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .cta { flex: none; }
  .rail { position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: var(--bg-inset); overflow: hidden; }
  .rail .fill { position: absolute; inset: 0; transform-origin: left; background: var(--accent-line); transition: transform var(--dur-slow) var(--ease-standard); }
  .rail.quiet .fill { background: var(--text-tertiary); }
  .body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); }
  .kpis { --kpi-columns: repeat(2, minmax(0, 1fr)); display: grid; min-width: 0; border-right: 1px solid var(--line-subtle); }
  .tile { min-width: 0; }
  .chart { min-width: 0; display: flex; flex-direction: column; }
  .chart-head { display: flex; align-items: center; min-height: var(--control-xl); padding: var(--space-1) var(--space-3) var(--space-1) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .chart-title { font-size: var(--type-base-size); line-height: var(--type-base-line); letter-spacing: var(--type-base-tracking); font-weight: var(--weight-medium); white-space: nowrap; }
  .chart-title .faint { margin-left: var(--space-1); font-size: var(--type-sm-size); letter-spacing: 0; font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .chart-body { flex: 1; padding: var(--space-4); }
  @media (max-width: 1279px) {
    .body { grid-template-columns: minmax(0, 1fr); }
    .kpis { --kpi-columns: repeat(4, minmax(0, 1fr)); border-right: 0; border-bottom: 1px solid var(--line-subtle); }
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
  }
`;
