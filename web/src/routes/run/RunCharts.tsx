// Run metrics section: KPI strip (`RunKpis`), metric chart panel (`RunChart`), two-row layout (`RunCharts`), and `RunSkeleton`.
import { computed, createUniqueId, css, For, Index, MediaQuery } from 'fw';
import { ETA_PENDING, progressText, workerSilent } from '$lib/api/progress';
import ChartSkeleton from '$lib/charts/ChartSkeleton';
import { UNIT_ZOOM_NOTE, unitZoomed } from '$lib/charts/domain';
import LineChart from '$lib/charts/LineChart';
import LossOptions from '$lib/charts/LossOptions';
import Sparkline from '$lib/charts/Sparkline';
import { media } from '$lib/design/tokens';
import { scoresTitle, type EvalSource } from '$lib/evaluated';
import { ago, axisMetric, conf, duration, eta, metric, num, pow10 } from '$lib/format';
import ErrorState from '$lib/ui/ErrorState';
import InfoButton from '$lib/ui/InfoButton';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import ChartRange from './ChartRange';
import Skeleton from '$lib/ui/Skeleton';
import Stat from '$lib/ui/Stat';
import { tooltip } from '$lib/ui/tooltip';
import { failedEpoch, LOSS_TERMS, scoreDelta } from './readings';
import type { RunModel } from './runModel';

/** Chart heights including legend band and x ticks (plots are 46 px less). */
export const TALL = 266;
export const SHORT = 186;
export const PHONE = 226;

export type ChartKind = 'map' | 'loss' | 'pr' | 'lr';

export interface RunChartProps {
  kind: ChartKind;
  model: RunModel;
  height: number;
  loading: boolean;
  queued?: boolean;
  evalOn?: EvalSource | null;
}

export interface RunChartsProps {
  model: RunModel;
  loading: boolean;
  evalOn: EvalSource | null;
  error?: unknown;
  retry: () => void;
  never: boolean;
  phone: boolean;
}

const epochTitle = (x: number) => `Epoch ${x.toFixed(x % 1 === 0 ? 0 : 1)}`;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function RunKpis(props: { model: RunModel; loading: boolean }) {
  const m = props.model;
  const run = () => m.run();
  const status = () => run().status;
  const closeId = `${createUniqueId()}-close`;
  const completed = () => status() === 'completed';
  const running = () => status() === 'running' || status() === 'stopping';
  const waiting = () => status() === 'queued' && run().step === 0;
  const ended = () => !m.live.get();
  const epochLoading = () => props.loading || m.pending.get();

  const epochCap = computed(() => {
    const r = run();
    if (r.status === 'queued') return 'Not started';
    if (running() && r.step === 0) return 'Starting the first epoch…';
    if (completed() && r.epoch < r.epochs) return r.best ? `stopped early: no better after ep ${r.best.epoch}` : 'stopped early';
    return m.mosaicOff.get() ? `${progressText(r)} · ${m.closeText.get().cap}` : progressText(r);
  });
  const mapLabel = computed(() =>
    running() ? 'mAP50-95 · latest' : waiting() || m.pending.get() ? 'mAP50-95' : completed() ? (m.final.get() ? 'mAP50-95 · final' : 'mAP50-95') : 'mAP50-95 · last',
  );
  const mapCap = computed(() => {
    const b = run().best, le = m.lastEpoch.get(), prev = m.prevEpoch.get();
    if (b?.map50_95 === 0) return m.noneYet.get();
    if (running() && le && prev) return `${scoreDelta(le.val.map50_95, prev.val.map50_95)} vs last${b ? ` · best ${metric(b.map50_95)}` : ''}`;
    return b ? `best ${metric(b.map50_95)} · ep ${b.epoch}` : m.firstEpoch.get();
  });
  const prCap = computed(() => {
    const le = m.lastEpoch.get();
    if (le && le.val.precision === 0 && le.val.recall === 0) return m.noneYet.get();
    if (!le) return m.firstEpoch.get();
    const pc = m.prConf.get();
    return pc != null ? `conf ${conf(pc)} · ep ${le.epoch}` : `best-F1 conf · ep ${le.epoch}`;
  });
  const ipsCap = computed(() => {
    const t = m.ips.get();
    return t.avg !== null ? `avg ${num(t.avg, 0)}` : waiting() ? 'Not started' : 'after the first step';
  });
  const timeValue = computed(() => {
    const r = run();
    if (ended()) return duration(m.elapsed.get());
    return running() && m.etaReady.get() && r.eta_s !== null ? eta(r.eta_s) : '—';
  });
  const timeCap = computed(() => {
    const r = run();
    if (ended()) return r.finished ? `ended ${ago(r.finished)}` : 'ended';
    if (r.status === 'queued') return 'Not started';
    if (m.held()) return workerSilent(r) ? 'Awaiting worker' : 'Reconnecting';
    if (!m.etaReady.get()) return ETA_PENDING;
    return m.elapsed.get() !== null ? `${duration(m.elapsed.get())} elapsed` : '';
  });
  const shownEpoch = () => (status() === 'failed' ? (failedEpoch(run()) ?? 0) : run().epoch);

  return (
    <section class="kpis" aria-label="Run summary">
      <div class="tile">
        <Stat label="Epoch" value={num(shownEpoch())} unit={`/ ${run().epochs}`} sub={epochCap.get()} />
        <div class="bar">
          <div
            class="track" role="progressbar" aria-label="Training progress" aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={completed() ? 100 : Math.floor(m.progress.get() * 100 + 1e-9)}
            aria-describedby={m.mosaicOff.get() ? closeId : undefined}
          >
            <div class="fill" class:live={running() && !m.held()} style:transform={`scaleX(${completed() ? 1 : m.progress.get()})`}></div>
            {m.mosaicOff.get() ? (
              <div class="close" class:over={completed() || m.progress.get() >= m.closeFrom.get()} style:left={`${m.closeFrom.get() * 100}%`} use:tooltip={m.closeText.get().full}></div>
            ) : null}
          </div>
          {m.mosaicOff.get() ? <span class="sr-only" id={closeId}>{m.closeText.get().full}</span> : null}
        </div>
      </div>
      <div class="tile"><Stat label={mapLabel.get()} value={metric(m.lastEpoch.get()?.val.map50_95)} sub={mapCap.get()} loading={epochLoading()} /></div>
      <div class="tile">
        <Stat
          label="Precision / Recall"
          value={m.lastEpoch.get() ? `${metric(m.lastEpoch.get()!.val.precision)} / ${metric(m.lastEpoch.get()!.val.recall)}` : '—'}
          sub={prCap.get()}
          loading={epochLoading()}
        />
      </div>
      <div class="tile ips">
        <Stat label={ended() && !waiting() ? 'Final throughput' : m.held() ? 'Last throughput' : 'Throughput'} value={num(m.lastStep.get()?.imgs_per_s, 0)} unit={m.lastStep.get() ? 'img/s' : undefined} sub={ipsCap.get()} loading={props.loading} />
        {m.ips.get().trend.length > 2 ? (
          <span class="spark" aria-hidden="true">
            <Sparkline values={m.ips.get().trend} width={96} height={24} color="var(--text-tertiary)" endColor={running() && !m.held() ? 'var(--accent-line)' : undefined} fill={false} />
          </span>
        ) : null}
      </div>
      <div class="tile time"><Stat label={ended() ? 'Duration' : 'Time left'} value={timeValue.get()} sub={timeCap.get()} /></div>
    </section>
  );
}

/** Single metric chart panel (`map`, `loss`, `pr`, or `lr` / `ips`) sharing x-axis and crosshair via `RunModel`. */
export function RunChart(props: RunChartProps) {
  const m = props.model, kind = props.kind, height = () => props.height;
  const unit = kind === 'map' || kind === 'pr';
  const ips = () => kind === 'lr' && m.lrView.get() === 'ips';
  const series = kind === 'map' ? m.mapSeries : kind === 'pr' ? m.prSeries : kind === 'loss' ? m.lossSeries : computed(() => (ips() ? m.ipsSeries : m.lrSeries).get());
  const lrFits = kind === 'lr' ? { lr: m.lrFit(height), ips: m.ipsFit(height) } : null;
  const fit = kind === 'loss' ? m.lossFit(height) : lrFits ? computed(() => (ips() ? lrFits.ips : lrFits.lr).get()) : m.unitFit(() => series.get(), height);
  const zoomed = computed(() => unit && unitZoomed(fit.get()));
  const live = computed(() => m.live.get() && m.run().status !== 'queued');
  const phone = new MediaQuery(media.phone, false);
  const laptopUp = new MediaQuery(media.laptopUp, false);
  const desktop = new MediaQuery(media.desktop, false);
  const tight = () => laptopUp.current && !desktop.current;

  const title = computed(() => (kind === 'map' ? `${scoresTitle(props.evalOn ?? null)} mAP` : kind === 'loss' ? 'Training loss' : kind === 'pr' ? 'Precision / Recall' : ips() ? 'Throughput' : 'Learning rate'));
  const qualifier = computed(() => {
    if (kind === 'map') return 'by epoch';
    if (kind === 'pr') {
      const pc = m.prConf.get();
      if (phone.current) return pc != null ? `best-F1 conf ${conf(pc)}` : 'at best-F1 conf';
      return pc != null ? `by epoch · at best-F1 conf (latest ${conf(pc)})` : "by epoch · at each epoch's best-F1 conf";
    }
    if (ips()) return 'images/s · smoothed';
    if (kind === 'lr') {
      if (tight()) return m.lrExp.get() ? `× ${pow10(m.lrExp.get())}` : m.schedule.get().split(' · ').at(-1)!;
      return m.lrExp.get() ? `${m.schedule.get()} · × ${pow10(m.lrExp.get())}` : m.schedule.get();
    }
    const raw = m.lastStep.get()?.loss.total;
    if (raw === undefined) return 'by epoch';
    const sl = m.smoothedLast.get(), ls = m.lossLogStatus.get();
    const base = sl !== undefined && !tight() ? `raw ${num(raw, 3)} · smoothed ${num(sl, 3)}` : `raw ${num(raw, 3)}`;
    return ls.fallbackLinear ? `${base} · values ≤ 0` : ls.skippedNonPositive && !tight() ? `${base} · ≤ 0 omitted` : base;
  });
  const empty = computed(() =>
    props.queued ? 'Curves appear here once training starts' : !unit ? 'Waiting for the first step…' : m.unvalidated.get() ? 'No validation: it ended before its first epoch finished.' : 'Waiting for the first validation…',
  );
  const lrScale = () => 10 ** m.lrExp.get();
  const lossHow = () => (
    <span class="terms-list"><For each={LOSS_TERMS} key={(t) => t[0]}>{(t) => <span><b>{t()[0]}</b>: {t()[1]}</span>}</For></span>
  );

  return (
    <Panel
      title={title.get()}
      meta={qualifier.get()}
      id={`chart-${kind}`}
      class="run-chart"
      actions={
        kind === 'map' && live.get()
          ? () => <ChartRange model={m} />
          : kind === 'loss'
            ? () => (
                <>
                  <InfoButton chart label="What the loss terms mean" text="What training lowers: total, the weighted sum of box (placement), cls (class) and dfl (edges)." how={lossHow} />
                  <LossOptions
                    bind:smoothing={m.smoothing}
                    bind:scale={m.scale}
                    logDisabled={m.lossLogStatus.get().hasAny && !m.lossLogStatus.get().hasPositive}
                    logNote={m.lossLogStatus.get().skippedNonPositive ? 'Values ≤ 0 are omitted on a log scale.' : null}
                  />
                </>
              )
            : kind === 'lr'
              ? () => <Segmented size="sm" label="Chart" bind:value={m.lrView} options={[{ value: 'lr', label: 'LR' }, { value: 'ips', label: 'Throughput' }]} />
              : undefined
      }
    >
      {props.loading || (unit && m.pending.get()) ? (
        <ChartSkeleton height={height()} />
      ) : (
        <>
          {!props.queued && !series.get().some((x) => x.points.length > 0 && !x.ghost) ? <div class="legend-slot" aria-hidden="true"></div> : null}
          <LineChart
            series={series.get()}
            height={height()}
            xDomain={m.xDomain.get()}
            xInteger
            bind:cursor={m.cursor}
            band
            future={m.future.get() && kind === 'map' ? m.future.get() : m.future.get() ? { x: m.future.get()!.x } : undefined}
            yDomain={fit.get()?.domain}
            yTickValues={fit.get() && !fit.get()!.log ? fit.get()!.ticks : undefined}
            yDecimals={fit.get() && !fit.get()!.log ? fit.get()!.decimals : undefined}
            yLog={!!fit.get()?.log}
            yFormat={ips() ? (v) => num(v, 0) : kind === 'lr' ? (v) => String(+(v / lrScale()).toFixed(2)) : undefined}
            valueFormat={ips() ? (v) => num(v, 0) : kind === 'lr' ? (v) => (v / lrScale()).toFixed(2) : unit ? (v) => axisMetric(v, fit.get()?.domain[1]) : (v) => metric(v)}
            xTitle={epochTitle}
            curve={unit ? 'monotone' : 'linear'}
            markers={kind === 'map' ? m.best.get() : undefined}
            legendBest={kind === 'map' ? m.bestLegend(fit.get()?.domain[1]) : undefined}
            endDots
            xMark={m.xMark.get()}
            xEvent={kind === 'map' || kind === 'loss' ? m.failEvent.get() : undefined}
            yLabel={zoomed.get() ? UNIT_ZOOM_NOTE : undefined}
            legendNote={unit ? m.latestEp.get() : m.stepEp.get()}
            label={`${title.get()} by epoch`}
            endLabels={kind === 'loss'}
            empty={empty.get()}
          />
        </>
      )}
    </Panel>
  );
}

export default function RunCharts(props: RunChartsProps) {
  const m = props.model;
  return (
    <section class="metrics" aria-label="Run metrics" data-tip-bounds>
      {props.error !== undefined ? (
        <div class="failed"><ErrorState error={props.error} title="Could not load this run's metrics" retry={props.retry} compact /></div>
      ) : props.never ? (
        <p class="never">No metrics: it ended before its first training step.</p>
      ) : (
        <>
          <RunKpis model={m} loading={props.loading} />
          <div class="row wide">
            <RunChart kind="map" model={m} height={props.phone ? PHONE : TALL} loading={props.loading} evalOn={props.evalOn} />
            <RunChart kind="loss" model={m} height={props.phone ? PHONE : TALL} loading={props.loading} />
          </div>
          {!props.phone ? (
            <div class="row wide">
              <RunChart kind="pr" model={m} height={SHORT} loading={props.loading} />
              <RunChart kind="lr" model={m} height={SHORT} loading={props.loading} />
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}

const skPanel = (head: JSX.Element, body: JSX.Element, cls = '') => (
  <div class={cls ? `sk-panel ${cls}` : 'sk-panel'}><div class="sk-ph">{head}</div>{body}</div>
);
const skChart = (height: number, title: string) => skPanel(<Skeleton w={title} h="14px" />, <div class="sk-pb"><ChartSkeleton height={height} /></div>);

/** Loading skeleton mirroring the Run detail layout (header, KPI strip, charts, samples, logs, rail). */
export function RunSkeleton() {
  return (
    <div class="loading" aria-busy="true" aria-label="Loading run">
      <div class="sk-head">
        <Skeleton w="140px" h="20px" r="var(--radius-full)" /><Skeleton w="240px" h="28px" /><Skeleton w="min(420px, 100%)" h="16px" />
      </div>
      <div class="sk-strip">
        <Index each={range(5)}>{() => <div class="sk-cell"><Skeleton w="56%" h="12px" /><Skeleton w="48%" h="24px" /><Skeleton w="68%" h="12px" /></div>}</Index>
      </div>
      <div class="sk-row2 wide">{skChart(TALL, '160px')}{skChart(TALL, '120px')}</div>
      <div class="sk-row2 even">{skChart(SHORT, '140px')}{skChart(SHORT, '112px')}</div>
      <div class="sk-pick"><Skeleton w="280px" h="28px" r="var(--radius-md)" /></div>
      <div class="sk-detail">
        <div class="sk-main">
          {skPanel(
            <><Skeleton w="128px" h="14px" /><span class="sk-ctl"><Skeleton w="160px" h="24px" r="var(--radius-md)" /><Skeleton w="120px" h="24px" r="var(--radius-md)" /></span></>,
            <div class="sk-pb">
              <div class="sk-bar"><Skeleton w="min(300px, 60%)" h="12px" /><Skeleton w="200px" h="12px" /></div>
              <div class="sk-tiles"><Index each={range(9)}>{() => <Skeleton h="auto" class="sk-tile" r="var(--radius-md)" />}</Index></div>
            </div>,
          )}
          {skPanel(
            <><Skeleton w="56px" h="14px" /><Skeleton w="128px" h="24px" r="var(--radius-md)" /></>,
            <div class="sk-lines"><Index each={range(9)}>{(_, i) => <Skeleton w={`${46 + ((i * 13) % 24)}%`} h="10px" />}</Index></div>,
            'sk-logs',
          )}
        </div>
        <div class="sk-rail">
          {skPanel(
            <Skeleton w="72px" h="14px" />,
            <div class="sk-rows">
              <Index each={range(8)}>{(_, i) => <div class="sk-row"><Skeleton w="8px" h="8px" r="2px" /><Skeleton w={`${56 + ((i * 23) % 40)}px`} h="12px" /><Skeleton w="40px" h="12px" /><Skeleton h="4px" /></div>}</Index>
            </div>,
          )}
          {skPanel(
            <Skeleton w="56px" h="14px" />,
            <div class="sk-rows">
              <Index each={range(6)}>{(_, i) => <div class="sk-row cfg"><Skeleton w={`${64 + ((i * 17) % 32)}px`} h="12px" /><Skeleton w={`${36 + ((i * 29) % 40)}px`} h="12px" /></div>}</Index>
            </div>,
          )}
        </div>
      </div>
    </div>
  );
}

css`
  .metrics { display: grid; gap: var(--space-4); min-width: 0; }
  .row { display: grid; gap: var(--space-4); align-items: stretch; min-width: 0; }
  .row.wide { grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); }
  .failed, .never { padding: var(--space-4); background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .never { margin: 0; color: var(--text-tertiary); }
  .terms-list { display: grid; gap: var(--space-1); }
  .legend-slot { height: calc(var(--type-sm-line) + var(--space-2)); }
  .kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: var(--line-subtle); background-clip: padding-box; border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; min-width: 0; }
  .tile { position: relative; display: grid; align-content: start; gap: var(--space-2); padding: var(--space-3) var(--space-4); background: var(--bg-panel); min-width: 0; }
  .tile :global(.sub) { white-space: normal; }
  .tile.ips { grid-template-columns: max-content minmax(0, 96px); justify-content: space-between; column-gap: var(--space-3); }
  .spark { align-self: center; display: flex; justify-content: flex-end; min-width: 0; overflow: hidden; }
  .spark :global(svg) { flex-shrink: 0; }
  .bar { position: relative; min-width: 0; }
  .track { position: relative; height: 4px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  .fill { position: absolute; inset: 0; transform-origin: left; background: var(--text-tertiary); border-radius: 2px; transition: transform var(--dur-slow) var(--ease-standard); }
  .fill.live { background: var(--accent-line); }
  .close { position: absolute; top: 0; bottom: 0; right: 0; background: repeating-linear-gradient(135deg, transparent 0 3px, var(--line-strong) 3px 4px); border-left: 1px solid var(--line-strong); }
  .close.over { background: repeating-linear-gradient(135deg, transparent 0 3px, var(--bg-panel) 3px 4.5px); border-left-color: var(--bg-panel); }
  .loading { display: grid; gap: var(--space-4); max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6); }
  .sk-head { display: grid; gap: var(--space-2); max-width: 100%; }
  .sk-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: var(--line-subtle); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; }
  .sk-cell { display: grid; grid-template-rows: 16px 32px 16px; align-items: center; gap: var(--space-1); padding: var(--space-3) var(--space-4); background: var(--bg-panel); }
  .sk-row2 { display: grid; gap: var(--space-4); }
  .sk-row2.wide { grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); }
  .sk-row2.even { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
  .sk-pick { display: none; }
  .sk-detail { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: var(--space-4); align-items: stretch; }
  .sk-main, .sk-rail { display: grid; grid-template-rows: auto minmax(0, 1fr); gap: var(--space-4); min-width: 0; }
  .sk-lines { display: grid; align-content: start; gap: 8px; min-height: 200px; padding: var(--space-2) var(--space-4) var(--space-4); }
  .sk-panel { background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; }
  .sk-ph { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); height: 40px; padding: 0 var(--space-3) 0 var(--space-4); }
  .sk-ctl { display: flex; gap: var(--space-2); }
  .sk-pb { display: grid; gap: var(--space-3); padding: 0 var(--space-4) var(--space-4); }
  .sk-bar { display: flex; align-items: center; justify-content: space-between; gap: var(--space-4); height: 24px; }
  .sk-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(152px, 1fr)); gap: var(--space-2); }
  .sk-tiles :global(.sk-tile) { aspect-ratio: 4 / 3; }
  .sk-tiles :global(.sk-tile:nth-child(9)) { display: none; }
  .sk-rows { display: grid; padding-bottom: var(--space-2); }
  .sk-row { display: grid; grid-template-columns: 8px minmax(0, 1fr) 40px 30%; align-items: center; gap: var(--space-2); height: 28px; padding: 0 var(--space-4); }
  .sk-row.cfg { grid-template-columns: auto auto; justify-content: space-between; }
  @media (max-width: 1279px) { .sk-tiles :global(.sk-tile:nth-child(9)) { display: block; } }
  @media (max-width: 1023px) {
    .row.wide, .sk-row2.wide, .sk-row2.even, .sk-detail { grid-template-columns: minmax(0, 1fr); }
    .kpis { grid-template-columns: repeat(6, minmax(0, 1fr)); }
    .tile { grid-column: span 2; }
    .tile.ips { grid-column: span 4; }
    .sk-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .sk-pick { display: block; }
    .sk-rail, .sk-logs, .sk-tiles :global(.sk-tile:nth-child(9)) { display: none; }
  }
  @media (max-width: 767px) {
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tile, .tile.ips { grid-column: auto; gap: var(--space-1); padding: var(--space-2); }
    .tile.ips { grid-template-columns: minmax(0, 1fr); }
    .tile :global(.value) { height: var(--type-xl-line); font-size: var(--type-xl-size); line-height: var(--type-xl-line); }
    .tile :global(.label) { white-space: normal; }
    .tile.time :global(.stat) { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-2); }
    .tile.time :global(.sub) { margin-left: auto; }
    .tile:last-child, .sk-cell:last-child { grid-column: 1 / -1; }
    .spark, .sk-row2.even, .sk-ctl :global(:first-child) { display: none; }
    .loading { padding: var(--space-4); }
    .sk-strip, .sk-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
`;
