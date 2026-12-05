// World Models tab: trained `.folo` world checkpoints, evaluation with horizon decay report, export dialog, weights download, and Open in Playground.
import Box from '$icons/box';
import Download from '$icons/download';
import Gauge from '$icons/gauge';
import Play from '$icons/play';
import Trash2 from '$icons/trash-2';
import Upload from '$icons/upload';
import { computed, css, effect, For, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { WorldEvalReport, WorldExportFormat, WorldExportResult, WorldModel } from '$lib/api/types';
import { bytes, compact, ms, num, pct } from '$lib/format';
import { prefs } from '$lib/prefs';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import KpiStrip from '$lib/ui/KpiStrip';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Stat from '$lib/ui/Stat';
import TableState from '$lib/ui/TableState';
import { toast } from '$lib/ui/toast';
import { formatPsnr, formatWorldSize } from './worldCanvas';

export interface ModelsTabProps {
  models: WorldModel[];
  loading: boolean;
  error: unknown;
  onRefresh: () => void;
  onOpenPlayground: (modelId: string) => void;
}

const EXPORT_FORMATS: { value: WorldExportFormat; label: string }[] = [
  { value: 'folo-f16', label: 'FOLO f16' },
  { value: 'folo-f32', label: 'FOLO f32' },
];

const formatDeltaPsnr = (v: number | null): string | undefined =>
  v === null ? undefined : `${v >= 0 ? '+' : ''}${num(v, 2)} dB vs copy-last`;

export default function ModelsTab(props: ModelsTabProps) {
  const selectedId = signal<string | null>(null);
  const evalBusyId = signal<string | null>(null);
  const evalOverride = signal<Record<string, WorldEvalReport>>({});

  // Export dialog state
  const exportModelTarget = signal<WorldModel | null>(null);
  const exportOpen = signal(false);
  const exportFormat = signal<WorldExportFormat>('folo-f16');
  const exportBusy = signal(false);
  const exportResult = signal<WorldExportResult | null>(null);
  const exportErr = signal<string | null>(null);

  let alive = true;
  let evalSeq = 0;
  let exportSeq = 0;
  onCleanup(() => {
    alive = false;
    evalSeq++;
    exportSeq++;
  });

  // Invalidate any in-flight export if the dialog closes
  effect(() => {
    if (!exportOpen.get()) {
      exportSeq++;
      exportBusy.set(false);
    }
  });

  effect(() => {
    const cur = untrack(() => selectedId.get());
    if (props.models.length && (!cur || !props.models.some((m) => m.id === cur))) {
      selectedId.set(props.models[0]!.id);
    } else if (!props.models.length && cur) {
      selectedId.set(null);
    }
  });

  const selectedModel = computed(() => props.models.find((m) => m.id === selectedId.get()) ?? null);
  const reportOf = (m: WorldModel): WorldEvalReport | null => evalOverride.get()[m.id] ?? m.eval ?? null;
  const selectedReport = computed(() => {
    const m = selectedModel.get();
    return m ? reportOf(m) : null;
  });

  async function runEval(m: WorldModel) {
    // page-level: table/panel evaluation action
    const seq = ++evalSeq;
    const api = hub.api;
    selectedId.set(m.id);
    evalBusyId.set(m.id);
    try {
      const report = await api.evalWorldModel(m.id, { solver: m.solver, denoise_steps: m.denoise_steps });
      if (!alive) return;
      evalOverride.set((prev) => ({ ...prev, [m.id]: report }));
      props.onRefresh();
      // page-level: evaluation runs from table/panel outside any dialog
      toast.success(`Evaluated ${m.name}`, `${formatPsnr(report.psnr_1step)} · ${num(report.fps, 1)} FPS`);
    } catch (err) {
      if (alive) toast.error(err, 'World model evaluation failed');
    } finally {
      if (alive && seq === evalSeq && evalBusyId.peek() === m.id) evalBusyId.set(null);
    }
  }

  function openExport(m: WorldModel) {
    exportSeq++;
    exportBusy.set(false);
    exportModelTarget.set(m);
    exportFormat.set('folo-f16');
    exportResult.set(null);
    exportErr.set(null);
    exportOpen.set(true);
  }

  function changeExportFormat(next: WorldExportFormat) {
    exportSeq++;
    exportBusy.set(false);
    exportFormat.set(next);
    exportResult.set(null);
    exportErr.set(null);
  }

  async function doExport() {
    const m = exportModelTarget.peek();
    if (!m || exportBusy.peek()) return;
    const format = exportFormat.peek();
    const seq = ++exportSeq;
    const api = hub.api;
    exportBusy.set(true);
    exportErr.set(null);
    exportResult.set(null);
    try {
      const res = await api.exportWorldModel(m.id, { format });
      if (!alive || seq !== exportSeq || !exportOpen.peek() || exportModelTarget.peek()?.id !== m.id || exportFormat.peek() !== format) return;
      exportResult.set(res);
    } catch (err) {
      if (!alive || seq !== exportSeq || !exportOpen.peek() || exportModelTarget.peek()?.id !== m.id || exportFormat.peek() !== format) return;
      exportErr.set(err instanceof Error ? err.message : String(err));
    } finally {
      if (alive && seq === exportSeq) exportBusy.set(false);
    }
  }

  async function removeModel(m: WorldModel) {
    // page-level: table row action
    try {
      await hub.api.deleteWorldModel(m.id);
      if (selectedId.peek() === m.id) selectedId.set(null);
      props.onRefresh();
      toast.info(`Deleted world model ${m.name}.`);
    } catch (err) {
      toast.error(err, 'Could not delete world model');
    }
  }

  return (
    <div class="world-models" data-world-tab="models">
      <Panel title="World Models" meta={props.models.length ? `${num(props.models.length)} checkpoints` : undefined} pad="none">
        <div class="scroll">
          <table class="table" aria-label="Trained world models">
            {props.models.length > 0 ? (
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="hide-sm" style:width="112px">Arch</th>
                  <th class="hide-md" style:width="120px">Res · Ctx</th>
                  <th class="hide-lg" style:width="128px">Sampler</th>
                  <th class="hide-lg" style:width="72px">Dtype</th>
                  <th class="r hide-md" style:width="128px">Params · Size</th>
                  <th class="r hide-sm" style:width="160px">PSNR · ACS · FPS</th>
                  <th class="r col-acts">Actions</th>
                </tr>
              </thead>
            ) : null}
            <tbody>
              {props.error && !props.models.length ? (
                <TableState cols={8}><ErrorState error={props.error} title="Could not load world models" retry={props.onRefresh} /></TableState>
              ) : !props.loading && props.models.length === 0 ? (
                <TableState cols={8}>
                  <EmptyState
                    icon={Box}
                    title="No world models yet"
                    description="Trained `.folo` world checkpoints appear here once a world training run completes."
                  />
                </TableState>
              ) : (
                <For each={props.models} key={(m) => m.id}>
                  {(m) => {
                    const ev = () => reportOf(m());
                    const isVae = () => m().imgsz === 0;
                    return (
                      <tr
                        class="link"
                        class:on={selectedId.get() === m().id}
                        tabindex={0}
                        aria-selected={selectedId.get() === m().id}
                        onclick={() => selectedId.set(m().id)}
                        onkeydown={(e) => {
                          if (e.target !== e.currentTarget) return;
                          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectedId.set(m().id); }
                        }}
                      >
                        <td>
                          <div class="name-cell">
                            <span class="name">{m().name}</span>
                            {(m().memory_channels ?? 0) > 0 ? <Badge mono>{`mem ${m().memory_channels}ch`}</Badge> : null}
                            {isVae() ? <Badge tone="accent">VAE</Badge> : m().latent_space ? <Badge tone="accent">Latent</Badge> : null}
                          </div>
                        </td>
                        <td class="hide-sm"><Ident value={m().arch} /></td>
                        <td class="hide-md num muted">{isVae() ? '—' : `${formatWorldSize(m().width, m().height, m().imgsz)} · ${m().context_frames}f`}</td>
                        <td class="hide-lg muted">{isVae() ? '—' : `${m().solver} · ${m().denoise_steps}s`}</td>
                        <td class="hide-lg">{m().precision ? <Badge mono>{m().precision}</Badge> : <span class="faint">—</span>}</td>
                        <td class="r hide-md num muted">{`${compact(m().params)} · ${bytes(m().bytes, prefs.units)}`}</td>
                        <td class="r num hide-sm">
                          {ev() ? `${formatPsnr(ev()!.psnr_1step)} · ${pct(ev()!.acs_acc, 0)} · ${num(ev()!.fps, 0)}` : '—'}
                        </td>
                        <td class="r" onclick={(e) => e.stopPropagation()}>
                          <div class="row-acts">
                            <Button
                              size="sm"
                              variant="primary"
                              icon={Play}
                              disabled={isVae()}
                              title={isVae() ? 'Spatial VAE codec — select as Spatial VAE in New World Run.' : undefined}
                              onclick={() => props.onOpenPlayground(m().id)}
                            >
                              Playground
                            </Button>
                            <span class="row-extra">
                              <Button
                                size="sm"
                                icon={Gauge}
                                disabled={isVae()}
                                title={isVae() ? 'Spatial VAE codecs cannot be evaluated as world rollouts.' : undefined}
                                loading={evalBusyId.get() === m().id}
                                onclick={() => void runEval(m())}
                              >
                                Evaluate
                              </Button>
                              <Button
                                size="sm"
                                variant="ghost"
                                icon={Upload}
                                disabled={isVae()}
                                aria-label={`Export ${m().name}`}
                                onclick={() => openExport(m())}
                              />
                              <Button
                                size="sm"
                                variant="ghost"
                                icon={Download}
                                aria-label={`Download ${m().name} weights`}
                                disabled={hub.mode === 'mock'}
                                title={hub.mode === 'mock' ? 'Binary weights download requires a live server.' : undefined}
                                href={hub.mode === 'mock' ? undefined : hub.api.worldModelWeightsUrl(m().id)}
                              />
                            </span>
                            <Button size="sm" variant="ghost" icon={Trash2} aria-label={`Delete ${m().name}`} onclick={() => void removeModel(m())} />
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

      {/* Selected Model Evaluation & Horizon Decay Report */}
      {selectedModel.get() && selectedModel.get()!.imgsz > 0 ? (
        <Panel
          title={`Evaluation · ${selectedModel.get()!.name}`}
          meta={
            [
              formatWorldSize(selectedModel.get()!.width, selectedModel.get()!.height, selectedModel.get()!.imgsz),
              (selectedModel.get()!.memory_channels ?? 0) > 0 ? `mem ${selectedModel.get()!.memory_channels}ch` : null,
              selectedModel.get()!.latent_space ? 'Latent' : null,
              selectedReport.get() ? `${ms(selectedReport.get()!.step_ms)} / frame` : 'not evaluated yet',
            ].filter(Boolean).join(' · ')
          }
          actions={() => {
            const m = selectedModel.get()!;
            return (
              <div class="eval-acts">
                <Button
                  size="sm"
                  icon={Gauge}
                  loading={evalBusyId.get() === m.id}
                  onclick={() => void runEval(m)}
                >
                  Run Evaluate
                </Button>
                <Button size="sm" variant="ghost" icon={Upload} aria-label={`Export ${m.name} from panel`} onclick={() => openExport(m)}>
                  Export
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  icon={Download}
                  aria-label={`Download ${m.name} weights from panel`}
                  disabled={hub.mode === 'mock'}
                  title={hub.mode === 'mock' ? 'Binary weights download requires a live server.' : undefined}
                  href={hub.mode === 'mock' ? undefined : hub.api.worldModelWeightsUrl(m.id)}
                >
                  Weights
                </Button>
              </div>
            );
          }}
        >
          {selectedReport.get() ? (
            <div class="eval-report" data-world-eval-report>
              <KpiStrip min="136px" label="World model evaluation summary">
                <Stat label="1-step PSNR" value={formatPsnr(selectedReport.get()!.psnr_1step)} sub={formatDeltaPsnr(selectedReport.get()!.copy_last_delta_psnr)} />
                <Stat label="1-step SSIM" value={num(selectedReport.get()!.ssim_1step, 3)} />
                <Stat label="ACS Accuracy" value={pct(selectedReport.get()!.acs_acc, 1)} sub={`div ${num(selectedReport.get()!.acs_div, 4)}`} />
                <Stat label="Interactive Speed" value={num(selectedReport.get()!.fps, 1)} unit="fps" sub={ms(selectedReport.get()!.step_ms)} />
                <Stat label="Reward MAE" value={selectedReport.get()!.reward_mae !== null ? num(selectedReport.get()!.reward_mae, 3) : '—'} sub={selectedReport.get()!.done_f1 !== null ? `Done F1 ${num(selectedReport.get()!.done_f1, 3)}` : undefined} />
              </KpiStrip>

              <div class="scroll">
                <table class="table dense" aria-label="Evaluation rollout horizon decay">
                  <thead>
                    <tr>
                      <th style:width="88px">Horizon</th>
                      <th class="r" style:width="96px">PSNR</th>
                      <th class="r" style:width="84px">SSIM</th>
                      <th class="r hide-sm" style:width="96px">MSE</th>
                      <th class="r hide-sm" style:width="96px">ΔL1</th>
                      <th class="rest hide-sm"></th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={selectedReport.get()!.rollout} key={(h) => h.horizon}>
                      {(h) => (
                        <tr>
                          <td class="num">{`${h().horizon}-step`}</td>
                          <td class="r num">{formatPsnr(h().psnr)}</td>
                          <td class="r num">{num(h().ssim, 3)}</td>
                          <td class="r num muted hide-sm">{num(h().mse, 4)}</td>
                          <td class="r num muted hide-sm">{num(h().delta_l1, 4)}</td>
                          <td class="rest hide-sm"></td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p class="muted-note">Run Evaluate to measure 1-step PSNR, action-conditioning sensitivity, interactive FPS, and autoregressive horizon decay.</p>
          )}
        </Panel>
      ) : null}

      <Dialog
        bind:open={exportOpen}
        title={exportModelTarget.get() ? `Export ${exportModelTarget.get()!.name}` : 'Export World Model'}
        description="Write a standalone `.folo` world weights file in f16 or f32 precision."
        footer={() => (
          <>
            <Button variant="ghost" onclick={() => exportOpen.set(false)}>Close</Button>
            <Button variant="primary" loading={exportBusy.get()} onclick={() => void doExport()}>Export</Button>
          </>
        )}
      >
        <div class="export-body">
          <Field label="Format" hint={hub.mode === 'mock' ? 'Demo mode previews the export path without writing to disk.' : undefined}>
            <Segmented<WorldExportFormat> label="Export format" value={exportFormat.get()} onchange={changeExportFormat} options={EXPORT_FORMATS} />
          </Field>
          {exportErr.get() ? <p class="err-msg" role="alert">{exportErr.get()}</p> : null}
          {exportResult.get() ? (
            <div class="export-res">
              <p class="mono">{exportResult.get()!.path}</p>
              <p class="muted-note num">{`${exportResult.get()!.format} · ${bytes(exportResult.get()!.bytes, prefs.units)}`}</p>
            </div>
          ) : null}
        </div>
      </Dialog>
    </div>
  );
}

css`
  .world-models { display: flex; flex-direction: column; gap: var(--space-4); }
  .scroll { overflow-x: auto; }
  .name-cell { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .col-acts { width: 296px; }
  .row-acts, .row-extra { display: inline-flex; align-items: center; gap: var(--space-1); justify-content: flex-end; flex-shrink: 0; }
  .eval-acts { display: flex; align-items: center; gap: var(--space-1); flex-wrap: wrap; max-width: 100%; }
  .eval-report { display: flex; flex-direction: column; gap: var(--space-4); min-width: 0; }
  .muted-note { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .export-body { display: flex; flex-direction: column; gap: var(--space-3); }
  .export-res { padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); display: flex; flex-direction: column; gap: var(--space-1); }
  .err-msg { font-size: var(--type-sm-size); color: var(--danger-text); }
  @media (max-width: 767px) { .col-acts { width: auto; } .row-extra { display: none; } }
`;
