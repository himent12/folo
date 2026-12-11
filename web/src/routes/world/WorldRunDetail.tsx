// Selected World Run detail view: diagnostics header, mid-run Playground launcher, KPI strip, loss/rollout/ACS charts, horizon table & filmstrips.
import Cloud from '$icons/cloud';
import Play from '$icons/play';
import { computed, css, effect, For, Index, signal, untrack } from 'fw';
import type { WorldCheckpointKind, WorldEpoch, WorldRun, WorldSample, WorldStep } from '$lib/api/types';
import LineChart, { type Series } from '$lib/charts/LineChart';
import { phaseLabel } from '$lib/cloud';
import { num, pct } from '$lib/format';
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
import HorizonTable from './HorizonTable';
import { formatPsnr, formatWorldSize } from './worldCanvas';

export type WorldPlaygroundTarget =
  | { kind: 'model'; modelId: string }
  | { kind: 'run'; runId: string; checkpoint: WorldCheckpointKind };

export interface ResolvedWorldSample {
  sample: WorldSample;
  src: string;
}

export interface WorldRunDetailProps {
  run: WorldRun;
  steps: WorldStep[];
  epochs: WorldEpoch[];
  samples: ResolvedWorldSample[];
  error: unknown;
  onOpenPlayground: (target: WorldPlaygroundTarget) => void;
}

type RolloutChartMetric = 'psnr' | 'ssim';

const CANONICAL_HORIZONS = [1, 4, 8, 16] as const;
const HORIZON_COLORS = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)'];
const ROLLOUT_METRIC_OPTIONS: { value: RolloutChartMetric; label: string }[] = [
  { value: 'psnr', label: 'PSNR' },
  { value: 'ssim', label: 'SSIM' },
];
const CHECKPOINT_OPTIONS: { value: WorldCheckpointKind; label: string }[] = [
  { value: 'best', label: 'best' },
  { value: 'last', label: 'last' },
];

export default function WorldRunDetail(props: WorldRunDetailProps) {
  const rolloutMetric = signal<RolloutChartMetric>('psnr');
  const checkpoint = signal<WorldCheckpointKind>('best');
  let lastRunId: string | null = null;

  // Keep checkpoint default aligned with the selected run and what it actually has on disk
  effect(() => {
    const r = props.run;
    untrack(() => {
      if (r.id !== lastRunId) {
        lastRunId = r.id;
        checkpoint.set(r.has_best ? 'best' : 'last');
        return;
      }
      if (r.has_best && !r.has_checkpoint) checkpoint.set('best');
      else if (!r.has_best && r.has_checkpoint) checkpoint.set('last');
      else if (r.has_best && r.has_checkpoint && checkpoint.get() !== 'best' && checkpoint.get() !== 'last') checkpoint.set('best');
    });
  });

  const evalEpochs = computed(() => {
    const measured = props.epochs.filter((e) => e.rollout.length > 0);
    return measured.length ? measured : props.epochs;
  });
  const latestEpoch = computed(() => {
    const list = evalEpochs.get();
    return list.length ? list[list.length - 1]! : null;
  });
  const sizeLabel = computed(() => formatWorldSize(props.run.config.width, props.run.config.height, props.run.config.imgsz));
  const memChannels = computed(() => props.run.config.memory_channels ?? 0);
  const bpttSteps = computed(() => props.run.config.bptt_steps ?? 1);
  const isLatent = computed(() => Boolean(props.run.config.vae_id));
  const isCloud = computed(() => Boolean(props.run.cloud || props.run.config.compute));
  const canPlayRun = computed(() => Boolean(props.run.has_best || props.run.has_checkpoint));
  const canPlay = computed(() => canPlayRun.get() || Boolean(props.run.model_id));
  const hasBothCheckpoints = computed(() => Boolean(props.run.has_best && props.run.has_checkpoint));

  const lossSeries = computed<Series[]>(() => [
    {
      id: 'total', label: 'Total', color: 'var(--chart-1)', fill: true,
      points: props.steps.map((s) => ({ x: s.step, y: s.loss.total })),
    },
    {
      id: 'flow', label: 'Flow', color: 'var(--chart-2)', dashed: true,
      points: props.steps.map((s) => ({ x: s.step, y: s.loss.flow })),
    },
  ]);

  const rolloutHorizons = computed<number[]>(() => {
    const seen = new Set<number>();
    for (const ep of props.epochs) {
      for (const h of ep.rollout) seen.add(h.horizon);
    }
    const canonical = CANONICAL_HORIZONS.filter((h) => seen.has(h));
    if (canonical.length > 0) return [...canonical];
    return [...seen].sort((a, b) => a - b).slice(0, 4);
  });

  const rolloutSeries = computed<Series[]>(() => {
    const metric = rolloutMetric.get();
    return rolloutHorizons.get().map((horizon, idx) => ({
      id: `h${horizon}`,
      label: `${horizon}-step`,
      color: HORIZON_COLORS[idx % HORIZON_COLORS.length]!,
      fill: idx === 0,
      dashed: idx >= 2,
      points: props.epochs.flatMap((ep) => {
        const entry = ep.rollout.find((h) => h.horizon === horizon);
        if (!entry) return [];
        const y = metric === 'psnr' ? entry.psnr : entry.ssim;
        return y !== null && Number.isFinite(y) ? [{ x: ep.epoch, y }] : [];
      }),
    }));
  });

  const ssimDomain = computed<[number, number]>(() => {
    let min = 0;
    for (const s of rolloutSeries.get()) {
      for (const p of s.points) {
        if (p.y < min) min = p.y;
      }
    }
    return min < 0 ? [Math.max(-1, Math.floor(min * 10) / 10), 1] : [0, 1];
  });

  const acsSeries = computed<Series[]>(() => [
    {
      id: 'acs_acc', label: 'ACS accuracy', color: 'var(--chart-3)', fill: true,
      points: evalEpochs.get().map((e) => ({ x: e.epoch, y: e.acs_acc * 100 })),
    },
  ]);

  function openPlayground() {
    const r = props.run;
    if (r.has_best || r.has_checkpoint) {
      const ckpt: WorldCheckpointKind = r.has_best && r.has_checkpoint
        ? checkpoint.peek()
        : r.has_best ? 'best' : 'last';
      props.onOpenPlayground({ kind: 'run', runId: r.id, checkpoint: ckpt });
    } else if (r.model_id) {
      props.onOpenPlayground({ kind: 'model', modelId: r.model_id });
    }
  }

  return (
    <div class="run-detail" data-world-run-detail>
      {/* Selected Run Header + Badges + One-Click Mid-Run Playground */}
      <Panel pad="none">
        <div class="detail-head">
          <div class="head-left">
            <h2 class="detail-name">{props.run.name}</h2>
            <StatusBadge run={props.run} />
            <Ident value={props.run.config.arch} />
            <Badge>{sizeLabel.get()}</Badge>
            {memChannels.get() > 0 ? <Badge>{`mem ${memChannels.get()}ch`}</Badge> : null}
            {bpttSteps.get() > 1 ? <Badge>{`BPTT ${bpttSteps.get()}`}</Badge> : null}
            {isLatent.get() ? <Badge tone="accent">Latent</Badge> : null}
            <span class="sampler">{`${props.run.config.solver} · ${props.run.config.denoise_steps} steps`}</span>
            {isCloud.get() ? (
              <Badge tone="info">
                <Cloud size={12} strokeWidth={1.75} aria-hidden="true" />
                <span>
                  {props.run.cloud
                    ? `Cloud · ${props.run.cloud.offer.gpu} · ${phaseLabel(props.run.cloud.phase)}`
                    : 'Cloud'}
                </span>
              </Badge>
            ) : null}
          </div>
          {canPlay.get() ? (
            <div class="play-acts" data-world-run-playground>
              {hasBothCheckpoints.get() ? (
                <Segmented<WorldCheckpointKind>
                  label="Checkpoint for Playground"
                  size="sm"
                  value={checkpoint.get()}
                  onchange={(v) => checkpoint.set(v)}
                  options={CHECKPOINT_OPTIONS}
                />
              ) : null}
              <Button size="sm" icon={Play} onclick={openPlayground}>
                Test in Playground
              </Button>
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

      {props.error ? <ErrorState compact error={props.error} title="Could not load run metrics" /> : null}

      <div class="charts-grid">
        <Panel title="Training loss" meta="by step">
          <LineChart label="World training loss by step" series={lossSeries.get()} height={200} xInteger />
        </Panel>
        <Panel
          title="Rollout horizon decay"
          meta="by epoch"
          actions={() => (
            <Segmented<RolloutChartMetric>
              label="Rollout decay metric"
              size="sm"
              value={rolloutMetric.get()}
              onchange={(v) => rolloutMetric.set(v)}
              options={ROLLOUT_METRIC_OPTIONS}
            />
          )}
        >
          <LineChart
            label={rolloutMetric.get() === 'psnr' ? 'Per-horizon rollout PSNR decay by epoch' : 'Per-horizon rollout SSIM decay by epoch'}
            series={rolloutSeries.get()}
            height={200}
            xInteger
            yDomain={rolloutMetric.get() === 'ssim' ? ssimDomain.get() : undefined}
            yFormat={rolloutMetric.get() === 'psnr' ? (v) => `${v.toFixed(1)} dB` : (v) => v.toFixed(2)}
          />
        </Panel>

        <Panel
          title="Action sensitivity (ACS)"
          meta="by epoch"
        >
          <LineChart
            label="Action-conditioning sensitivity accuracy over epochs"
            series={acsSeries.get()}
            legendNote={latestEpoch.get() ? `Divergence ${num(latestEpoch.get()!.acs_div, 3)}` : undefined}
            valueFormat={(v) => `${num(v, 1)}%`}
            height={180}
            xInteger
            yDomain={[0, 100]}
            yFormat={(v) => `${Math.round(v)}%`}
          />
        </Panel>

        <Panel title="Rollout metrics" meta={latestEpoch.get() ? `Epoch ${latestEpoch.get()!.epoch}` : undefined} pad="none">
          <HorizonTable label="Autoregressive rollout horizon decay" rows={latestEpoch.get()?.rollout ?? []} />
        </Panel>
      </div>

      {/* Epoch Rollout samples */}
      <Panel title="Rollout samples" meta={props.samples.length ? `epoch ${props.samples[0]!.sample.epoch}` : undefined}>
        {props.samples.length ? (
          <div class="sample-list">
            <p class="sample-key">Ground truth above, prediction below. PSNR in dB per step.</p>
            <For each={props.samples} key={(it) => it.sample.sample_id}>
              {(it) => (
                <div class="sample-card">
                  <div class="sample-head">
                    <Meta>
                      <Ident kind="id" value={it().sample.episode_id} />
                      <span>{`From frame ${it().sample.start_frame}`}</span>
                      <span>{`${it().sample.horizon} steps`}</span>
                    </Meta>
                  </div>
                  <img class="filmstrip" src={it().src} alt={`Rollout filmstrip ${it().sample.sample_id}`} />
                  <div class="psnr-row num" aria-label="PSNR per step in dB">
                    <Index each={it().sample.psnr_per_step}>
                      {(v, i) => <span title={`Step ${i + 1} PSNR`}>{v() === null ? '—' : v()!.toFixed(1)}</span>}
                    </Index>
                  </div>
                </div>
              )}
            </For>
          </div>
        ) : (
          <p class="muted-note">Rollout filmstrips appear after validation epochs.</p>
        )}
      </Panel>
    </div>
  );
}

css`
  .run-detail { display: flex; flex-direction: column; gap: var(--space-4); }
  .detail-head { padding: var(--space-4); display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
  .head-left { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; min-width: 0; }
  .metrics { --kpi-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line-subtle); border-radius: 0 0 var(--radius-lg) var(--radius-lg); overflow: hidden; }
  .head-left :global(.badge) { white-space: normal; height: auto; min-height: 20px; overflow-wrap: anywhere; }
  .detail-name { font-size: var(--type-lg-size); overflow-wrap: anywhere; font-weight: var(--weight-semibold); color: var(--text-primary); }
  .play-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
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
    .metrics { --kpi-columns: repeat(2, minmax(0, 1fr)); }
    .metrics :global(.stat) { padding-inline: var(--space-2); }
    .metrics :global(.value) { font-size: var(--type-xl-size); white-space: normal; height: auto; overflow-wrap: anywhere; }
    .play-acts { width: 100%; justify-content: space-between; }
  }
`;
