// World Training Runs tab: runs table, New World Run dialog, Stop/Delete actions, and live SSE Run Detail with charts & rollout filmstrips.
import Activity from '$icons/activity';
import CircleStop from '$icons/circle-stop';
import Plus from '$icons/plus';
import Trash2 from '$icons/trash-2';
import { computed, css, effect, For, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type {
  WorldArch, WorldDataset, WorldEpoch, WorldOdeSolver, WorldRun, WorldSample, WorldStep,
} from '$lib/api/types';
import LineChart, { type Series } from '$lib/charts/LineChart';
import { deviceName, num, pct } from '$lib/format';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import KpiStrip from '$lib/ui/KpiStrip';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Stat from '$lib/ui/Stat';
import StatusBadge from '$lib/ui/StatusBadge';
import Switch from '$lib/ui/Switch';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import { formatPsnr } from './worldCanvas';

export interface RunsTabProps {
  runs: WorldRun[];
  datasets: WorldDataset[];
  loading: boolean;
  error: unknown;
  onRefresh: () => void;
}

const ACTIVE_STATUS = new Set(['queued', 'running', 'stopping']);
const TERMINAL_STATUS = new Set(['completed', 'failed', 'stopped']);
type ResolvedSample = { sample: WorldSample; src: string };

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

function mergeSamples(existing: ResolvedSample[], incoming: ResolvedSample[]): ResolvedSample[] {
  const byId = new Map<string, ResolvedSample>();
  for (const s of incoming) byId.set(s.sample.sample_id, s);
  for (const s of existing) byId.set(s.sample.sample_id, s);
  return [...byId.values()]
    .sort((a, b) => b.sample.epoch - a.sample.epoch || a.sample.sample_id.localeCompare(b.sample.sample_id))
    .slice(0, 4);
}
const ARCH_OPTIONS: { value: WorldArch; label: string }[] = [
  { value: 'folo-world-n', label: 'folo-world-n' },
  { value: 'folo-world-s', label: 'folo-world-s' },
  { value: 'folo-world-m', label: 'folo-world-m' },
];
const SOLVER_OPTIONS: { value: WorldOdeSolver; label: string }[] = [
  { value: 'euler', label: 'Euler' },
  { value: 'midpoint', label: 'Midpoint' },
  { value: 'heun', label: 'Heun' },
];

export default function RunsTab(props: RunsTabProps) {
  const selectedId = signal<string | null>(null);
  const liveRun = signal<WorldRun | null>(null);
  const steps = signal<WorldStep[]>([]);
  const epochs = signal<WorldEpoch[]>([]);
  const samples = signal<{ sample: WorldSample; src: string }[]>([]);
  const detailErr = signal<unknown>(null);

  // New run dialog state
  const createOpen = signal(false);
  const formDatasetId = signal('');
  const formName = signal('');
  const formArch = signal<WorldArch>('folo-world-n');
  const formEpochs = signal(40);
  const formImgsz = signal(64);
  const formContext = signal(4);
  const formSolver = signal<WorldOdeSolver>('euler');
  const formDenoise = signal(4);
  const formReward = signal(true);
  const formDone = signal(false);
  const createBusy = signal(false);
  const createErr = signal<string | null>(null);

  // Auto-select first run & default dataset (without clobbering a freshly created run before list refresh finishes)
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

  // Sync fresh list snapshots (e.g. model_id or terminal status) into liveRun without regressing live SSE progress
  effect(() => {
    const id = selectedId.get();
    if (!id) return;
    const fromList = props.runs.find((r) => r.id === id);
    if (!fromList) return;
    untrack(() => {
      liveRun.set((cur) => {
        if (!cur || cur.id !== id) return fromList;
        const best = (fromList.best?.val_psnr_1step ?? -Infinity) > (cur.best?.val_psnr_1step ?? -Infinity) ? fromList.best : cur.best;
        return {
          ...fromList,
          step: Math.max(fromList.step, cur.step),
          epoch: Math.max(fromList.epoch, cur.epoch),
          best,
          status: TERMINAL_STATUS.has(cur.status) && !TERMINAL_STATUS.has(fromList.status) ? cur.status : fromList.status,
          error: fromList.error ?? cur.error,
          model_id: fromList.model_id ?? cur.model_id,
        };
      });
    });
  });

  effect(() => {
    const cur = untrack(() => formDatasetId.get());
    if (props.datasets.length && (!cur || !props.datasets.some((d) => d.id === cur))) {
      formDatasetId.set(props.datasets[0]!.id);
    }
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
            liveRun.set((cur) => {
              if (!cur || cur.id !== id) return fetchedRun;
              const best = (fetchedRun.best?.val_psnr_1step ?? -Infinity) > (cur.best?.val_psnr_1step ?? -Infinity) ? fetchedRun.best : cur.best;
              return {
                ...fetchedRun,
                step: Math.max(fetchedRun.step, cur.step),
                epoch: Math.max(fetchedRun.epoch, cur.epoch),
                best,
                status: TERMINAL_STATUS.has(cur.status) && !TERMINAL_STATUS.has(fetchedRun.status) ? cur.status : fetchedRun.status,
                error: fetchedRun.error ?? cur.error,
                model_id: fetchedRun.model_id ?? cur.model_id,
              };
            });
            if (becameTerminal || gainedModel) props.onRefresh();
          }
        },
        (e) => {
          if (!closed && !sig.aborted) detailErr.set(e);
        },
      );
    };

    // Subscribe FIRST, and also re-sync history once the initial SSE status event confirms subscription is live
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
          const prevBest = cur.best?.val_psnr_1step ?? -Infinity;
          const nextBest = ep.val_psnr_1step !== null && ep.val_psnr_1step > prevBest
            ? { epoch: ep.epoch, val_psnr_1step: ep.val_psnr_1step, val_ssim_1step: ep.val_ssim_1step, acs_acc: ep.acs_acc }
            : cur.best;
          return { ...cur, epoch: Math.max(cur.epoch, ep.epoch), best: nextBest };
        });
      },
      sample: (s) => {
        if (closed) return;
        void api.worldFrameUrl(s.filmstrip_url).then((src) => {
          if (!closed) samples.set((prev) => mergeSamples([{ sample: s, src }], prev));
        }, () => {});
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
  const latestEpoch = computed(() => {
    const eps = epochs.get();
    return eps.length ? eps[eps.length - 1]! : null;
  });

  const lossSeries = computed<Series[]>(() => [
    {
      id: 'total', label: 'Total', color: 'var(--chart-1)', fill: true,
      points: steps.get().map((s) => ({ x: s.step, y: s.loss.total })),
    },
    {
      id: 'flow', label: 'Flow', color: 'var(--chart-2)', dashed: true,
      points: steps.get().map((s) => ({ x: s.step, y: s.loss.flow })),
    },
  ]);

  const qualitySeries = computed<Series[]>(() => [
    {
      id: 'psnr', label: 'Val PSNR (dB)', color: 'var(--chart-1)', fill: true,
      points: epochs.get().filter((e) => e.val_psnr_1step !== null).map((e) => ({ x: e.epoch, y: e.val_psnr_1step! })),
    },
    {
      id: 'acs', label: 'ACS Acc (%)', color: 'var(--chart-3)', dashed: true,
      points: epochs.get().map((e) => ({ x: e.epoch, y: e.acs_acc * 100 })),
    },
  ]);

  const datasetOptions = computed(() => props.datasets.map((d) => ({ value: d.id, label: d.name })));

  async function submitCreate(e: SubmitEvent) {
    e.preventDefault();
    if (!formDatasetId.peek()) { createErr.set('Select a world dataset first.'); return; }
    createBusy.set(true);
    createErr.set(null);
    try {
      const created = await hub.api.createWorldRun({
        dataset_id: formDatasetId.peek(),
        name: formName.peek().trim() || undefined,
        arch: formArch.peek(),
        epochs: Math.max(1, formEpochs.peek()),
        imgsz: Math.max(16, formImgsz.peek()),
        context_frames: Math.max(1, formContext.peek()),
        solver: formSolver.peek(),
        denoise_steps: Math.max(1, formDenoise.peek()),
        predict_reward: formReward.peek(),
        predict_done: formDone.peek(),
      });
      createOpen.set(false);
      formName.set('');
      liveRun.set(created);
      selectedId.set(created.id);
      props.onRefresh();
      toast.success(`Started world run ${created.name}.`);
    } catch (err) {
      createErr.set(err instanceof Error ? err.message : String(err));
    } finally {
      createBusy.set(false);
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
        title="World Training Runs"
        meta={props.runs.length ? `${num(props.runs.length)} runs` : undefined}
        pad="none"
        actions={() => (
          <Button
            variant="primary"
            size="sm"
            icon={Plus}
            disabled={props.datasets.length === 0}
            onclick={() => { createErr.set(null); createOpen.set(true); }}
          >
            New World Run
          </Button>
        )}
      >
        <div class="scroll">
          <table class="table" aria-label="World training runs">
            {props.runs.length > 0 ? (
              <thead>
                <tr>
                  <th>Name</th>
                  <th style:width="104px">Status</th>
                  <th class="hide-md" style:width="120px">Arch</th>
                  <th class="hide-md" style:width="128px">Dataset</th>
                  <th class="r hide-sm" style:width="96px">Epoch</th>
                  <th class="r hide-sm" style:width="104px">Best PSNR</th>
                  <th class="r hide-lg" style:width="88px">ACS Acc</th>
                  <th class="hide-lg" style:width="144px">Device</th>
                  <th class="r" style:width="64px">Actions</th>
                </tr>
              </thead>
            ) : null}
            <tbody>
              {props.error && !props.runs.length ? (
                <TableState cols={9}><ErrorState error={props.error} title="Could not load world runs" retry={props.onRefresh} /></TableState>
              ) : !props.loading && props.runs.length === 0 ? (
                <TableState cols={9}>
                  <EmptyState
                    icon={Activity}
                    title="No world runs yet"
                    description="Start a world training run on any registered world dataset to watch live flow-matching loss, PSNR, action conditioning accuracy, and rollout samples."
                    actions={props.datasets.length > 0 ? () => <Button icon={Plus} onclick={() => createOpen.set(true)}>New World Run</Button> : undefined}
                  />
                </TableState>
              ) : (
                <For each={props.runs} key={(r) => r.id}>
                  {(r) => (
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
                      <td><span class="name">{r().name}</span></td>
                      <td><StatusBadge plain run={r()} /></td>
                      <td class="hide-md"><Ident value={r().config.arch} /></td>
                      <td class="hide-md muted">{r().dataset_name ?? r().config.dataset_id}</td>
                      <td class="r num hide-sm">{`${r().epoch} / ${r().epochs}`}</td>
                      <td class="r num hide-sm">{formatPsnr(r().best?.val_psnr_1step)}</td>
                      <td class="r num hide-lg">{r().best ? pct(r().best!.acs_acc, 1) : '—'}</td>
                      <td class="hide-lg muted">{deviceName(r().device)}</td>
                      <td class="r" onclick={(e) => e.stopPropagation()}>
                        <div class="row-acts">
                          {ACTIVE_STATUS.has(r().status) ? (
                            <Button size="sm" variant="ghost" icon={CircleStop} aria-label={`Stop ${r().name}`} onclick={() => void stopRun(r())} />
                          ) : (
                            <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${r().name}`} onclick={() => void removeRun(r())} />
                          )}
                        </div>
                      </td>
                    </tr>
                  )}
                </For>
              )}
            </tbody>
          </table>
        </div>
      </Panel>

      {/* Selected Live Run Detail */}
      {activeRun.get() ? (
        <div class="run-detail" data-world-run-detail>
          <KpiStrip min="144px" label="Selected world run metrics">
            <Stat label="Epoch" value={`${activeRun.get()!.epoch} / ${activeRun.get()!.epochs}`} sub={activeRun.get()!.status} />
            <Stat label="Best 1-step PSNR" value={formatPsnr(activeRun.get()!.best?.val_psnr_1step)} sub={activeRun.get()!.best ? `ep ${activeRun.get()!.best!.epoch}` : undefined} />
            <Stat label="Best SSIM" value={activeRun.get()!.best ? num(activeRun.get()!.best!.val_ssim_1step, 3) : '—'} />
            <Stat label="ACS Accuracy" value={activeRun.get()!.best ? pct(activeRun.get()!.best!.acs_acc, 1) : '—'} sub={latestEpoch.get() ? `div ${num(latestEpoch.get()!.acs_div, 3)}` : undefined} />
            <Stat label="Sampler" value={`${activeRun.get()!.config.solver}`} sub={`${activeRun.get()!.config.denoise_steps} steps · ${activeRun.get()!.config.imgsz}px`} />
          </KpiStrip>

          {detailErr.get() ? <ErrorState compact error={detailErr.get()} title="Could not load run metrics" /> : null}

          <div class="charts-grid">
            <Panel title="Training Loss" meta="by step">
              <LineChart label="World training loss by step" series={lossSeries.get()} height={200} xInteger />
            </Panel>
            <Panel title="Validation Quality" meta="PSNR & ACS by epoch">
              <LineChart label="Validation PSNR and ACS accuracy by epoch" series={qualitySeries.get()} height={200} xInteger />
            </Panel>
          </div>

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
            <Panel title="Rollout Filmstrip Samples" meta={samples.get().length ? `epoch ${samples.get()[0]!.sample.epoch}` : undefined}>
              {samples.get().length ? (
                <div class="sample-list">
                  <For each={samples.get()} key={(it) => it.sample.sample_id}>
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
      ) : null}

      <Dialog
        bind:open={createOpen}
        title="New World Training Run"
        description="Train an action-conditioned flow-matching world model on a registered dataset."
        footer={() => (
          <>
            <Button variant="ghost" onclick={() => createOpen.set(false)}>Cancel</Button>
            <Button variant="primary" type="submit" form="world-run-form" loading={createBusy.get()}>Start Training</Button>
          </>
        )}
      >
        <form id="world-run-form" class="dialog-form" onsubmit={(e) => void submitCreate(e)}>
          <Field label="World dataset" for="wrun-ds" error={createErr.get()}>
            <Select id="wrun-ds" label="World dataset" value={formDatasetId.get()} options={datasetOptions.get()} onchange={(v) => formDatasetId.set(v)} />
          </Field>
          <Field label="Run name" for="wrun-name" optional>
            <Input id="wrun-name" placeholder="Auto from dataset + arch" value={formName.get()} oninput={(e) => formName.set((e.currentTarget as HTMLInputElement).value)} />
          </Field>
          <Field label="Architecture">
            <Segmented<WorldArch> label="World model architecture" size="sm" value={formArch.get()} onchange={(v) => formArch.set(v)} options={ARCH_OPTIONS} />
          </Field>
          <div class="two-col">
            <Field label="Epochs" for="wrun-ep">
              <Input id="wrun-ep" type="number" value={formEpochs.get()} oninput={(e) => formEpochs.set(Number((e.currentTarget as HTMLInputElement).value) || 40)} />
            </Field>
            <Field label="Resolution (px)" for="wrun-imgsz">
              <Input id="wrun-imgsz" type="number" value={formImgsz.get()} oninput={(e) => formImgsz.set(Number((e.currentTarget as HTMLInputElement).value) || 64)} />
            </Field>
          </div>
          <div class="two-col">
            <Field label="Context frames" for="wrun-ctx">
              <Input id="wrun-ctx" type="number" value={formContext.get()} oninput={(e) => formContext.set(Number((e.currentTarget as HTMLInputElement).value) || 4)} />
            </Field>
            <Field label="Denoise steps" for="wrun-denoise">
              <Input id="wrun-denoise" type="number" value={formDenoise.get()} oninput={(e) => formDenoise.set(Number((e.currentTarget as HTMLInputElement).value) || 4)} />
            </Field>
          </div>
          <Field label="ODE solver">
            <Segmented<WorldOdeSolver> label="ODE solver" size="sm" value={formSolver.get()} onchange={(v) => formSolver.set(v)} options={SOLVER_OPTIONS} />
          </Field>
          <Switch label="Predict scalar reward" checked={formReward.get()} onchange={(v) => formReward.set(v)} />
          <Switch label="Predict terminal (done) flag" checked={formDone.get()} onchange={(v) => formDone.set(v)} />
        </form>
      </Dialog>
    </div>
  );
}

css`
  .world-runs { display: flex; flex-direction: column; gap: var(--space-4); }
  .scroll { overflow-x: auto; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .row-acts { display: inline-flex; align-items: center; gap: var(--space-1); }
  .run-detail { display: flex; flex-direction: column; gap: var(--space-4); }
  .charts-grid, .detail-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); align-items: start; }
  .sample-list { display: flex; flex-direction: column; gap: var(--space-3); }
  .sample-card { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .sample-head { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .filmstrip { width: 100%; height: auto; image-rendering: pixelated; border-radius: var(--radius-xs); border: 1px solid var(--line-default); }
  .psnr-row { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .muted-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .dialog-form { display: flex; flex-direction: column; gap: var(--space-3); }
  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
  @media (max-width: 1023px) { .charts-grid, .detail-grid { grid-template-columns: minmax(0, 1fr); } }
  @media (max-width: 767px) { .two-col { grid-template-columns: minmax(0, 1fr); } }
`;
