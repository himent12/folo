// Selected World Run detail view: diagnostics header, mid-run Playground launcher, KPI strip, loss/rollout/ACS charts, horizon table & filmstrips.
import Cloud from '$icons/cloud';
import Play from '$icons/play';
import { computed, css, effect, For, signal, untrack } from 'fw';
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
import TableState from '$lib/ui/TableState';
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
      id: 'acs_acc', label: 'ACS Acc (%)', color: 'var(--chart-3)', fill: true,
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
      <Panel>
        <div class="detail-head">
          <div class="head-left">
            <span class="detail-name">{props.run.name}</span>
            <StatusBadge run={props.run} />
            <Ident value={props.run.config.arch} />
            <Badge mono>{sizeLabel.get()}</Badge>
            {memChannels.get() > 0 ? <Badge mono>{`mem ${memChannels.get()}ch`}</Badge> : null}
            {bpttSteps.get() > 1 ? <Badge mono>{`BPTT ${bpttSteps.get()}`}</Badge> : null}
            {isLatent.get() ? <Badge tone="accent">Latent</Badge> : null}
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
              <Button variant="primary" size="sm" icon={Play} onclick={openPlayground}>
                Test in Playground
              </Button>
            </div>
          ) : null}
        </div>
      </Panel>

      <KpiStrip min="144px" label="Selected world run metrics">
        <Stat label="Epoch" value={`${props.run.epoch} / ${props.run.epochs}`} sub={props.run.status} />
        <Stat label="Best 1-step PSNR" value={formatPsnr(props.run.best?.val_psnr_1step)} sub={props.run.best ? `ep ${props.run.best.epoch}` : undefined} />
        <Stat label="Best SSIM" value={props.run.best ? num(props.run.best.val_ssim_1step, 3) : '—'} />
        <Stat label="ACS Accuracy" value={props.run.best ? pct(props.run.best.acs_acc, 1) : '—'} sub={latestEpoch.get() ? `div ${num(latestEpoch.get()!.acs_div, 3)}` : undefined} />
        <Stat label="Sampler" value={props.run.config.solver} sub={`${props.run.config.denoise_steps} steps · ${sizeLabel.get()}`} />
      </KpiStrip>

      {props.error ? <ErrorState compact error={props.error} title="Could not load run metrics" /> : null}

      <div class="charts-grid">
        <Panel title="Training Loss" meta="by step">
          <LineChart label="World training loss by step" series={lossSeries.get()} height={200} xInteger />
        </Panel>
        <Panel
          title="Rollout Horizon Decay"
          meta={rolloutMetric.get() === 'psnr' ? 'PSNR (dB) by epoch' : 'SSIM by epoch'}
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
      </div>

      <Panel
        title="Action Sensitivity (ACS)"
        meta={latestEpoch.get() ? `latest ${pct(latestEpoch.get()!.acs_acc, 1)} · div ${num(latestEpoch.get()!.acs_div, 3)}` : 'by epoch'}
      >
        <LineChart
          label="Action-conditioning sensitivity accuracy over epochs"
          series={acsSeries.get()}
          height={180}
          xInteger
          yDomain={[0, 100]}
          yFormat={(v) => `${Math.round(v)}%`}
        />
      </Panel>

      <div class="detail-grid">
        {/* Horizon Decay Table */}
        <Panel title="Horizon Decay" meta={latestEpoch.get() ? `epoch ${latestEpoch.get()!.epoch}` : undefined} pad="none">
          <div class="scroll">
            <table class="table dense" aria-label="Autoregressive rollout horizon decay">
              <thead>
                <tr>
                  <th style:width="80px">Horizon</th>
                  <th class="r" style:width="96px">PSNR</th>
                  <th class="r" style:width="80px">SSIM</th>
                  <th class="r hide-sm" style:width="88px">MSE</th>
                  <th class="r hide-sm" style:width="88px">ΔL1</th>
                </tr>
              </thead>
              <tbody>
                {latestEpoch.get()?.rollout.length ? (
                  <For each={latestEpoch.get()!.rollout} key={(h) => h.horizon}>
                    {(h) => (
                      <tr>
                        <td class="num">{`${h().horizon}-step`}</td>
                        <td class="r num">{formatPsnr(h().psnr)}</td>
                        <td class="r num">{num(h().ssim, 3)}</td>
                        <td class="r num muted hide-sm">{num(h().mse, 4)}</td>
                        <td class="r num muted hide-sm">{num(h().delta_l1, 4)}</td>
                      </tr>
                    )}
                  </For>
                ) : (
                  <TableState cols={5}><p class="muted-note">No validation epochs recorded yet.</p></TableState>
                )}
              </tbody>
            </table>
          </div>
        </Panel>

        {/* Epoch Rollout Filmstrip Samples */}
        <Panel title="Rollout Filmstrip Samples" meta={props.samples.length ? `epoch ${props.samples[0]!.sample.epoch}` : undefined}>
          {props.samples.length ? (
            <div class="sample-list">
              <For each={props.samples} key={(it) => it.sample.sample_id}>
                {(it) => (
                  <div class="sample-card">
                    <div class="sample-head">
                      <Meta>
                        <span>{it().sample.episode_id}</span>
                        <span>{`start f${it().sample.start_frame}`}</span>
                        <span>{`${it().sample.horizon} steps`}</span>
                      </Meta>
                    </div>
                    <img class="filmstrip" src={it().src} alt={`Rollout filmstrip ${it().sample.sample_id}`} />
                    <p class="psnr-row num">
                      {`PSNR: ${it().sample.psnr_per_step.map((v) => (v === null ? '—' : v.toFixed(1))).join(' · ')} dB`}
                    </p>
                  </div>
                )}
              </For>
            </div>
          ) : (
            <p class="muted-note">Rollout filmstrips appear after validation epochs.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}

css`
  .run-detail { display: flex; flex-direction: column; gap: var(--space-4); }
  .detail-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
  .head-left { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; min-width: 0; }
  .detail-name { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .play-acts { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .scroll { overflow-x: auto; }
  .charts-grid, .detail-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); align-items: start; }
  .sample-list { display: flex; flex-direction: column; gap: var(--space-3); }
  .sample-card { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .sample-head { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .filmstrip { width: 100%; height: auto; image-rendering: pixelated; border-radius: var(--radius-xs); border: 1px solid var(--line-default); }
  .psnr-row { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .muted-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  @media (max-width: 1023px) { .charts-grid, .detail-grid { grid-template-columns: minmax(0, 1fr); } }
`;
