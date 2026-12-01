// Export model dialog: direct FOLO f16 / ONNX download, server-side ONNX export with switches & dynamic axes, and CLI commands.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import Info from '$icons/info';
import Plug from '$icons/plug';
import { bindable, computed, css, effect, For, onCleanup, signal, tick } from 'fw';
import { f16FileName, onnxFileName } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { ExportFormat, ExportResult, Model, OnnxSwitches } from '$lib/api/types';
import { bytes } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import { safeFilename, scheduleBlobRevoke } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import CommandLine from '$lib/ui/CommandLine';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Segmented from '$lib/ui/Segmented';
import { toast } from '$lib/ui/toast';
import {
  buildExportCli, buildPredictCli, buildQuantizeCli, buildValCli, ONNX_AXES_OPTIONS, onnxSwitchesForRequest,
  PREDICT_SNIPPET_OPTIONS, QUANTIZE_PRESET_OPTIONS, type OnnxDynamicAxes, type PredictSnippetMode, type QuantizePreset,
} from './helpers';

export interface ExportDialogProps { model: Model; open?: boolean; datasetPath?: string | null; evalSplit?: string | null; }

const FORMATS: { value: ExportFormat; label: string; ext: string; desc: string; bytesPerParam: number }[] = [
  { value: 'folo-f16', label: 'FOLO f16', ext: '.folo', desc: 'Native weights in half precision. Loads instantly in `folo predict` and `folo serve`.', bytesPerParam: 2.03 },
  { value: 'onnx', label: 'ONNX', ext: '.onnx', desc: 'Open standard graph for ONNX Runtime, TensorRT or OpenVINO. Full precision (float32) unless you pick half precision.', bytesPerParam: 4.1 },
];
const SWITCH_OPTIONS: { key: 'decode' | 'dynamic' | 'half'; label: string; desc: string }[] = [
  { key: 'decode', label: 'Decode boxes in the graph', desc: 'Outputs boxes and class scores instead of the raw head. NMS still runs outside.' },
  { key: 'dynamic', label: 'Dynamic input size', desc: 'Any batch, and any height and width in multiples of 32.' },
  { key: 'half', label: 'Half precision (f16)', desc: 'f16 weights, input and outputs: about half the file size.' },
];
const toSeg = <T extends string>(opts: readonly { value: T; label: string }[]) => opts.map((o) => ({ value: o.value, label: o.label }));
const [AXES_SEG, PREDICT_SEG, QUANTIZE_SEG] = [toSeg(ONNX_AXES_OPTIONS), toSeg(PREDICT_SNIPPET_OPTIONS), toSeg(QUANTIZE_PRESET_OPTIONS)];
const OFF = { decode: false, dynamic: false, half: false };

const InlineCode = (p: { text: string }) => (
  <For each={p.text.split('`')} key={(_, i) => i}>{(part, i) => <>{i() % 2 ? <span class="mono">{part()}</span> : part()}</>}</For>
);

function ExportCliPanel(props: {
  model: Model; format: ExportFormat; decode: boolean; half: boolean; axes: OnnxDynamicAxes;
  showAxesPicker: boolean; datasetPath?: string | null; evalSplit?: string | null;
}) {
  const [open, predictMode, saveThresholds, useThresholds, quantizePreset, cliAxes] = [
    signal(false), signal<PredictSnippetMode>('sahi'), signal(true), signal(false), signal<QuantizePreset>('auto'), signal<OnnxDynamicAxes>(props.axes),
  ];
  effect(() => cliAxes.set(props.axes));
  const activeAxes = computed<OnnxDynamicAxes>(() => (props.showAxesPicker ? cliAxes.get() : props.axes));
  const thresholdsFile = computed(() => safeFilename(`${props.model.name || 'model'}-thresholds`, 'json'));
  const exportCmd = computed(() => buildExportCli(props.model, { format: props.format, decode: props.decode, half: props.half, axes: activeAxes.get() }));
  const valCmd = computed(() => buildValCli(props.model, { datasetPath: props.datasetPath, split: props.evalSplit, saveThresholds: saveThresholds.get(), thresholdsPath: thresholdsFile.get() }));
  const predictCmd = computed(() => buildPredictCli(props.model, predictMode.get(), { thresholdsPath: useThresholds.get() ? thresholdsFile.get() : null }));
  const predictDesc = computed(() => PREDICT_SNIPPET_OPTIONS.find((o) => o.value === predictMode.get())?.desc ?? '');
  const quantizeCmd = computed(() => buildQuantizeCli(props.model, quantizePreset.get()));
  const quantizeDesc = computed(() => QUANTIZE_PRESET_OPTIONS.find((o) => o.value === quantizePreset.get())?.desc ?? '');
  const placeholder = computed(() => exportCmd.get().placeholder ?? valCmd.get().placeholder ?? predictCmd.get().placeholder ?? quantizeCmd.get().placeholder);

  const checkBox = (checked: () => boolean, onChange: (v: boolean) => void, label: JSX.Element) => (
    <label class="cli-check">
      <input type="checkbox" checked={checked()} onchange={(e) => onChange((e.currentTarget as HTMLInputElement).checked)} />
      <span class="cbox" aria-hidden="true"><Check size={11} strokeWidth={2.5} /></span><span>{label}</span>
    </label>
  );

  return (
    <div class="cli-wrap" data-export-cli>
      <button type="button" class="cli-toggle" aria-expanded={open.get()} onclick={() => open.set(!open.peek())}>
        <ChevronRight size={14} class={open.get() ? 'chev open' : 'chev'} aria-hidden="true" />
        <span class="cli-title">CLI commands</span><span class="cli-meta">export, val, predict &amp; quantize</span>
      </button>
      {open.get() ? (
        <div class="cli-body">
          <div class="cli-block">
            <div class="cli-head"><span class="cli-label">Export</span>{props.format === 'onnx' && props.showAxesPicker ? <Segmented label="CLI dynamic ONNX axes" size="sm" bind:value={cliAxes} options={AXES_SEG} /> : null}</div>
            <CommandLine command={exportCmd.get().line} label="Export CLI command" copied="Run this command to export the model from the CLI." />
          </div>
          <div class="cli-block">
            <div class="cli-head"><span class="cli-label">Validate &amp; calibrate</span>{checkBox(() => saveThresholds.get(), (v) => saveThresholds.set(v), <>Save thresholds</>)}</div>
            <CommandLine command={valCmd.get().line} label="Validate CLI command" copied={saveThresholds.get() ? 'Run this command to evaluate and save calibrated per-class thresholds JSON.' : 'Run this command to evaluate the model from the CLI.'} />
            <p class="cli-hint">
              {saveThresholds.get() ? <>Writes calibrated global and per-class F1 thresholds via <span class="mono">--save-thresholds</span> for <span class="mono">folo predict --thresholds</span> or Playground import.</> : <>Evaluate mAP, precision, and recall on your dataset.</>}
            </p>
          </div>
          <div class="cli-block">
            <div class="cli-head"><span class="cli-label">Predict</span><Segmented label="Predict snippet mode" size="sm" bind:value={predictMode} options={PREDICT_SEG} /></div>
            {checkBox(() => useThresholds.get(), (v) => useThresholds.set(v), <>Use calibrated thresholds (<span class="mono">--thresholds</span>)</>)}
            <CommandLine command={predictCmd.get().line} label="Predict CLI command" copied="Run this command to run inference with this model." />
            <p class="cli-hint"><InlineCode text={predictDesc.get()} /></p>
          </div>
          <div class="cli-block">
            <div class="cli-head"><span class="cli-label">Quantize (int8)</span><Segmented label="Quantize selective-f32 policy" size="sm" bind:value={quantizePreset} options={QUANTIZE_SEG} /></div>
            <CommandLine command={quantizeCmd.get().line} label="Quantize CLI command" copied="Run this command to calibrate int8 weights with selective-f32 sensitivity." />
            <p class="cli-hint"><InlineCode text={quantizeDesc.get()} /></p>
          </div>
          {placeholder.get() ? <p class="cli-hint">Replace <span class="mono">&lt;path to {placeholder.get()}&gt;</span> with your local weights file path.</p> : null}
        </div>
      ) : null}
    </div>
  );
}

export default function ExportDialog(props: ExportDialogProps) {
  const open = bindable(props, 'open', false);
  const model = () => props.model;
  const demo = computed(() => hub.api.mock);
  const [format, switches, axes] = [signal<ExportFormat>('folo-f16'), signal(OFF), signal<OnnxDynamicAxes>('static')];
  const [switchesOk, dynamicAxesOk, onnxDirect] = [signal(false), signal(false), signal(false)];
  const [capsState, capsError, capsAttempt] = [signal<'idle' | 'loading' | 'ready' | 'error'>('idle'), signal<unknown>(null), signal(0)];
  const [done, file, phase, result, error, copied] = [signal<ExportFormat | 'file' | null>(null), signal<File | null>(null), signal<'idle' | 'running' | 'done' | 'error'>('idle'), signal<ExportResult | null>(null), signal<unknown>(null), signal(false)];
  const status = new DialogStatus();
  const clearCaps = () => { switchesOk.set(false); dynamicAxesOk.set(false); onnxDirect.set(false); };

  effect(() => {
    void hub.epoch; void capsAttempt.get();
    if (!open.get()) { capsState.set('idle'); capsError.set(null); return; }
    const ctrl = new AbortController();
    capsState.set('loading'); capsError.set(null);
    hub.api.system(ctrl.signal).then(
      (s) => {
        if (ctrl.signal.aborted) return;
        const f = s.features ?? [];
        switchesOk.set(f.includes('export_onnx_switches')); dynamicAxesOk.set(f.includes('export_dynamic_axes')); onnxDirect.set(f.includes('weights_onnx'));
        capsState.set('ready');
      },
      (e) => { if (!ctrl.signal.aborted) { clearCaps(); capsError.set(e); capsState.set('error'); } },
    );
    return () => ctrl.abort();
  });

  const checkingOnnx = computed(() => !demo.get() && format.get() === 'onnx' && capsState.get() === 'loading');
  const onnxCapsFailed = computed(() => !demo.get() && format.get() === 'onnx' && capsState.get() === 'error');
  const onnxSwitches = computed(() => switchesOk.get() || onnxDirect.get());
  const perParam = (f: (typeof FORMATS)[number]) => (f.value === 'onnx' && onnxSwitches.get() && switches.get().half ? 2.05 : f.bytesPerParam);
  const estimate = (b: number) => bytes(b, prefs.units);
  const onnxName = computed(() => onnxFileName(model().name, onnxSwitches.get() && switches.get().half, onnxSwitches.get() && switches.get().decode));
  const splitAxesActive = computed(() => dynamicAxesOk.get() && (axes.get() === 'batch' || axes.get() === 'hw'));
  const direct = computed(() => !demo.get() && (format.get() === 'folo-f16' || (onnxDirect.get() && !splitAxesActive.get())));
  const directName = computed(() => (format.get() === 'onnx' ? onnxName.get() : f16FileName(model().name)));
  const picked = computed(() => FORMATS.find((f) => f.value === format.get())!);

  const announcement = computed(() => {
    const ph = phase.get();
    if (ph === 'running') return direct.get() ? `Preparing ${directName.get()}…` : `Exporting ${model().name}…`;
    if (ph !== 'done') return '';
    if (demo.get()) return 'Demo preview: no file was created.';
    const f = file.get();
    if (f) return `Downloaded ${f.name}, ${bytes(f.size, prefs.units)}.`;
    const r = result.get();
    return r ? `Export finished: ${r.path.split('/').pop() ?? r.path}, ${bytes(r.bytes, prefs.units)}.` : '';
  });
  const previewName = computed(() => { const r = result.get(); return format.get() === 'onnx' ? onnxName.get() : r ? (r.path.split('/').pop() ?? r.path) : ''; });

  let [uiRun, destroyed, lastModelId, lastEpoch] = [0, false, model().id, hub.epoch];
  let copiedTimer: ReturnType<typeof setTimeout> | undefined;
  let statusEl: HTMLElement | undefined;

  effect(() => { if (hub.epoch !== lastEpoch) { lastEpoch = hub.epoch; clearCaps(); reset(); } });
  effect(() => { if (model().id !== lastModelId) { lastModelId = model().id; reset(); } });
  effect(() => {
    const ph = phase.get();
    if (!open.get() || (ph !== 'done' && ph !== 'error')) return;
    void tick().then(() => {
      if (destroyed || !open.peek() || phase.peek() !== ph) return;
      const dlg = statusEl?.closest('dialog');
      if (!dlg) return;
      const active = document.activeElement;
      if (active && active !== document.body && active !== dlg && dlg.contains(active)) return;
      (dlg.querySelector<HTMLElement>('footer .primary') ?? dlg.querySelector<HTMLElement>('footer button:not(:disabled), footer a[href]') ?? dlg).focus({ preventScroll: true });
    });
  });
  onCleanup(() => { destroyed = true; clearTimeout(copiedTimer); copiedTimer = undefined; });

  const focusCheckedFormat = () => {
    const dlg = statusEl?.closest('dialog');
    (dlg?.querySelector<HTMLElement>('input[name="export-format"]:checked') ?? dlg?.querySelector<HTMLElement>('input[name="export-format"]'))?.focus({ preventScroll: true });
  };
  const retryCaps = () => {
    capsAttempt.set(capsAttempt.peek() + 1);
    void tick().then(() => { if (!destroyed && open.peek() && (!document.activeElement || document.activeElement === document.body)) focusCheckedFormat(); });
  };
  function endedClosed(modelName: string, ownsUi: boolean, e?: unknown) {
    // page-level: only called once the dialog is closed, moved to another model, or unmounted.
    if (e !== undefined) toast.error(e, `Could not export ${modelName}`);
    if (ownsUi) reset();
  }

  async function runExport(task: (m: Model, owns: () => boolean) => Promise<void>) {
    const [id, m, epoch] = [++uiRun, model(), hub.epoch];
    phase.set('running'); error.set(null);
    const owns = () => !destroyed && id === uiRun && model().id === m.id;
    try { await task(m, owns); }
    catch (e) {
      if (hub.epoch !== epoch) return;
      const ownsUi = owns();
      if (!ownsUi || !open.peek()) return endedClosed(m.name, ownsUi, e);
      error.set(e); phase.set('error');
    }
  }

  function downloadFile() {
    if (phase.peek() === 'running') return;
    const epoch = hub.epoch;
    void runExport(async (m, owns) => {
      const api = hub.api;
      const f = await (format.peek() === 'onnx' ? api.onnxFile(m.id, onnxSwitches.peek() ? { ...switches.peek() } : {}) : api.f16File(m.id));
      if (hub.epoch !== epoch) return;
      const ownsUi = owns();
      if (ownsUi) { file.set(f); done.set('file'); phase.set('done'); }
      if (api.mock) return;
      const url = URL.createObjectURL(f);
      try { Object.assign(document.createElement('a'), { href: url, download: f.name, rel: 'noopener' }).click(); }
      catch (e) { URL.revokeObjectURL(url); throw e; }
      scheduleBlobRevoke(url, 60_000);
      if (!ownsUi || !open.peek()) {
        // page-level: dialog closed or switched model while download ran.
        toast.success(`Downloaded ${f.name}`, bytes(f.size, prefs.units));
        endedClosed(m.name, ownsUi);
      }
    });
  }

  function start() {
    if (phase.peek() === 'running' || checkingOnnx.peek() || onnxCapsFailed.peek()) return;
    if (direct.peek()) return downloadFile();
    const [epoch, isDemo] = [hub.epoch, demo.peek()];
    void runExport(async (m, owns) => {
      const [fmt, sw] = [format.peek(), switches.peek()];
      const reqSwitches: OnnxSwitches | undefined = fmt === 'onnx' && onnxSwitches.peek() ? onnxSwitchesForRequest({ decode: sw.decode, half: sw.half, axes: axes.peek(), supportsSplitAxes: dynamicAxesOk.peek() }) : undefined;
      const r = await hub.api.exportModel(m.id, fmt, reqSwitches);
      if (hub.epoch !== epoch) return;
      const ownsUi = owns();
      if (ownsUi) { result.set(r); done.set(fmt); phase.set('done'); }
      if (!ownsUi || !open.peek()) {
        // page-level: dialog closed or switched model while export ran.
        if (isDemo) toast.info('Demo preview', `Exporting ${m.name} created no file.`);
        else toast.success(`Exported ${m.name}`, `${r.path} · ${bytes(r.bytes, prefs.units)}`);
        endedClosed(m.name, ownsUi);
      }
    });
  }

  async function copy() {
    const r = result.peek();
    if (!r) return;
    try {
      await navigator.clipboard.writeText(r.path);
      if (destroyed) return;
      copied.set(true);
      clearTimeout(copiedTimer);
      copiedTimer = setTimeout(() => { copiedTimer = undefined; if (!destroyed) copied.set(false); }, 1600);
    } catch {
      if (!destroyed) status.error(new Error('Your browser blocked clipboard access; select the path and copy it by hand.'), 'Could not copy the path');
    }
  }

  function reset() {
    uiRun++; clearTimeout(copiedTimer); copiedTimer = undefined; status.clear();
    done.set(null); switches.set(OFF); axes.set('static'); phase.set('idle');
    result.set(null); file.set(null); error.set(null); copied.set(false);
  }

  const switchOf = (key: 'decode' | 'dynamic' | 'half') => ({
    get: () => switches.get()[key],
    set: (v: boolean) => { if (key === 'dynamic') axes.set(v ? 'full' : 'static'); switches.set({ ...switches.peek(), [key]: v }); },
  });
  const axesBind = { get: () => axes.get(), set: (next: OnnxDynamicAxes) => { axes.set(next); switches.set({ ...switches.peek(), dynamic: next !== 'static' }); } };
  const close = () => open.set(false);
  const onclose = () => { if (phase.peek() !== 'running') reset(); };
  const exportAnother = () => { reset(); void tick().then(() => { if (!destroyed && open.peek() && phase.peek() === 'idle') focusCheckedFormat(); }); };
  const switchDesc = (o: (typeof SWITCH_OPTIONS)[number]) =>
    o.key === 'decode' && model().head === 'o2o' ? 'Outputs end-to-end detections [batch, K, 6] (up to 300 per image) directly from the graph — no external NMS needed.'
      : o.key === 'dynamic' && dynamicAxesOk.get() && axes.get() === 'batch' ? 'Symbolic batch only, fixed height and width.'
        : o.key === 'dynamic' && dynamicAxesOk.get() && axes.get() === 'hw' ? 'Fixed batch 1, symbolic height and width in multiples of 32.'
          : o.desc;

  const footer = () => (
    <>
      {phase.get() === 'done' ? (
        <>
          <button type="button" class="another" onclick={exportAnother}>Export another</button>
          {demo.get() ? <><Button onclick={close}>Done</Button><Button variant="primary" icon={Plug} href={href('/settings')} onclick={close}>Connect to a server</Button></> : <Button variant="primary" onclick={close}>Done</Button>}
        </>
      ) : (
        <>
          <Button variant="ghost" onclick={close}>Cancel</Button>
          <Button variant="primary" icon={Download} loading={phase.get() === 'running' || checkingOnnx.get()} disabled={onnxCapsFailed.get()} onclick={start}>
            {checkingOnnx.get() ? 'Checking server…' : phase.get() === 'error' ? 'Retry' : direct.get() ? <>Download <span class="mono file">{directName.get()}</span></> : 'Export'}
          </Button>
        </>
      )}
    </>
  );

  return (
    <Dialog bind:open={open} title="Export model" description={`Write ${model().name} to a file you can deploy.`} onclose={onclose} status={status} footer={footer}>
      <p class="sr-only" role="status" ref={(e) => (statusEl = e)}>{announcement.get()}</p>
      {phase.get() === 'done' && demo.get() ? (
        <div class="done">
          <div class="done-head"><span class="ok quiet" aria-hidden="true"><Info size={14} /></span><span>Demo preview: no file was created</span></div>
          <p class="note">On a server, this writes <span class="mono">{previewName.get()}</span>, about {estimate(model().params * perParam(picked.get()))}. The demo's models are not real networks, so there is no file to save or download.</p>
        </div>
      ) : phase.get() === 'done' && file.get() ? (
        <div class="done">
          <div class="done-head"><span class="ok" aria-hidden="true"><Check size={14} strokeWidth={2.25} /></span><span>Downloaded</span><span class="size num">{bytes(file.get()!.size, prefs.units)}</span></div>
          <div class="path"><code class="mono">{file.get()!.name}</code></div>
          <p class="note">Your browser saved it to its downloads folder. Nothing was written on the server.</p>
        </div>
      ) : phase.get() === 'done' && result.get() ? (
        <div class="done">
          <div class="done-head"><span class="ok" aria-hidden="true"><Check size={14} strokeWidth={2.25} /></span><span>Export finished</span><span class="size num">{bytes(result.get()!.bytes, prefs.units)}</span></div>
          <div class="where">
            <span class="where-label">Saved on the server at</span>
            <div class="path"><code class="mono">{result.get()!.path}</code><Button size="sm" variant="ghost" icon={copied.get() ? Check : Copy} aria-label="Copy path" onclick={copy} /></div>
          </div>
          {done.get() === 'onnx' ? (
            onnxDirect.get() ? <p class="note">Split dynamic-axis ONNX exports (<span class="mono">--dynamic-batch</span> / <span class="mono">--dynamic-hw</span>) stay on the machine running <span class="mono">folo serve</span>. Pick Static or Full dynamic for direct browser download.</p>
              : <p class="note">Studio cannot download ONNX files yet: the file stays on the machine running <span class="mono">folo serve</span>. Copy it from there, or run <span class="mono">folo export --format onnx</span> where you need it.</p>
          ) : null}
        </div>
      ) : (
        <>
          <fieldset disabled={phase.get() === 'running'}>
            <legend class="overline">Format</legend>
            <For each={FORMATS} key={(f) => f.value}>
              {(f) => (
                <>
                  <label class="opt" class:on={format.get() === f().value}>
                    <input type="radio" name="export-format" value={f().value} bind:group={format} />
                    <span class="radio" aria-hidden="true"></span>
                    <span class="opt-text">
                      <span class="opt-top"><span class="opt-name">{f().label}</span><span class="ext mono">{f().ext}</span><span class="est num">≈ {estimate(model().params * perParam(f()))}</span></span>
                      <span class="opt-desc"><InlineCode text={f().desc} /></span>
                    </span>
                  </label>
                  {f().value === 'onnx' && onnxSwitches.get() ? (
                    <div class="switches" class:off={format.get() !== 'onnx'} role="group" aria-label="ONNX options">
                      <For each={SWITCH_OPTIONS} key={(o) => o.key}>
                        {(o) => (
                          <label class="sw-opt">
                            <input type="checkbox" bind:checked={switchOf(o().key)} disabled={format.get() !== 'onnx'} />
                            <span class="box" aria-hidden="true"><Check size={12} strokeWidth={2.5} /></span>
                            <span class="opt-text"><span class="sw-name">{o().label}</span><span class="opt-desc">{switchDesc(o())}</span></span>
                          </label>
                        )}
                      </For>
                      {dynamicAxesOk.get() && format.get() === 'onnx' ? (
                        <div class="axes-row">
                          <span class="axes-label">Dynamic axes</span>
                          <Segmented label="Dynamic ONNX axes" size="sm" disabled={phase.get() === 'running'} bind:value={axesBind} options={AXES_SEG} />
                          {splitAxesActive.get() && onnxDirect.get() && !demo.get() ? <span class="opt-desc">Exports to the server exports folder (direct download supports Static or Full).</span> : null}
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                </>
              )}
            </For>
          </fieldset>
          {phase.get() !== 'running' ? (
            <ExportCliPanel model={model()} format={format.get()} decode={switches.get().decode} half={switches.get().half} axes={axes.get()} showAxesPicker={!dynamicAxesOk.get()} datasetPath={props.datasetPath} evalSplit={props.evalSplit} />
          ) : null}
          {demo.get() && phase.get() !== 'running' ? <p class="demo-note"><Info size={14} aria-hidden="true" /><span>Demo: no file is created. Connect to a server to export real weights.</span></p> : null}
          {phase.get() === 'running' ? (
            <div class="progress"><div class="bar" aria-hidden="true"><span></span></div><span class="faint">{direct.get() ? <>Preparing <span class="mono">{directName.get()}</span>…</> : <>Exporting {model().name}…</>}</span></div>
          ) : onnxCapsFailed.get() ? (
            <div class="err"><ErrorState error={capsError.get()} title="Could not check ONNX support" retry={retryCaps} compact /></div>
          ) : phase.get() === 'error' ? (
            <div class="err"><ErrorState error={error.get()} title="Export failed" compact /></div>
          ) : null}
        </>
      )}
    </Dialog>
  );
}

css`
  fieldset { border: 0; padding: 0; margin: 0; display: grid; gap: var(--space-2); min-width: 0; }
  legend { padding: 0; margin-bottom: var(--space-2); }
  .opt { position: relative; display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-panel); cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard); }
  .opt:hover { border-color: var(--line-strong); }
  .opt.on { border-color: var(--line-strong); box-shadow: inset 0 0 0 0.5px var(--line-strong); background: var(--bg-raised); }
  fieldset:disabled .opt { cursor: default; opacity: 0.6; }
  input { position: absolute; opacity: 0; width: 1px; height: 1px; }
  .radio { flex-shrink: 0; width: 14px; height: 14px; margin-top: 4px; border-radius: 50%; border: 1px solid var(--line-control); background: var(--bg-inset); transition: border-color var(--dur-fast) var(--ease-standard); }
  .on .radio { border: 4px solid var(--text-primary); background: var(--bg-panel); }
  input:focus-visible + .radio, input:focus-visible + .box, .cli-check input:focus-visible + .cbox { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
  .opt-text { flex: 1; min-width: 0; display: grid; gap: 2px; }
  .opt-top { display: flex; align-items: baseline; gap: var(--space-2); }
  .opt-name { font-weight: var(--weight-medium); }
  .ext, .opt-desc, .where-label { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .est { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .progress { display: grid; gap: var(--space-2); margin-top: var(--space-4); font-size: var(--type-sm-size); }
  .bar { position: relative; height: 4px; border-radius: var(--radius-full); background: var(--bg-active); overflow: hidden; }
  .bar span { position: absolute; inset: 0 auto 0 0; width: 36%; border-radius: inherit; background: var(--accent-line); animation: slide 1.1s var(--ease-standard) 55; }
  @keyframes slide { from { transform: translateX(-100%); } to { transform: translateX(280%); } }
  @media (prefers-reduced-motion: reduce) { .bar span { width: 100%; opacity: 0.5; } }
  .err { margin-top: var(--space-4); }
  .done { display: grid; gap: var(--space-3); }
  .done-head { display: flex; align-items: center; gap: var(--space-2); font-weight: var(--weight-medium); }
  .ok { display: grid; place-items: center; width: 20px; height: 20px; border-radius: 50%; background: var(--success-muted); color: var(--success-text); }
  .ok.quiet { background: var(--bg-active); color: var(--text-secondary); }
  .size { margin-left: auto; color: var(--text-secondary); font-weight: var(--weight-regular); }
  .path { display: flex; align-items: center; gap: var(--space-2); padding: 4px 4px 4px var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .path code { flex: 1; min-width: 0; overflow-wrap: anywhere; font-size: var(--type-sm-size); color: var(--text-primary); }
  .note { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .note .mono, .axes-label { color: var(--text-secondary); }
  .switches { display: grid; padding: 0 var(--space-3) var(--space-1) calc(var(--space-6) + 14px); }
  .axes-row { display: grid; gap: var(--space-1); margin-top: var(--space-2); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .axes-label, .file { font-size: var(--type-sm-size); }
  .sw-opt { position: relative; display: flex; align-items: flex-start; gap: var(--space-3); padding: var(--space-1) 0; cursor: pointer; }
  .box, .cbox { flex-shrink: 0; display: grid; place-items: center; width: 14px; height: 14px; border-radius: var(--radius-xs); border: 1px solid var(--line-control); background: var(--bg-inset); color: transparent; }
  .box {
    margin-top: 3px; /* grid-ok: centres the 14 px box on the 20 px line */
    transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard);
  }
  .sw-opt:hover .box { border-color: var(--line-control-hover); }
  .off .sw-opt { cursor: default; }
  .off .sw-name, .off .opt-desc { color: var(--text-disabled); }
  .off .sw-opt:hover .box { border-color: var(--line-control); }
  input:checked + .box, .cli-check input:checked + .cbox { border-color: var(--text-primary); background: var(--text-primary); color: var(--bg-panel); }
  @media (pointer: coarse) { .sw-opt { min-height: 44px; align-items: center; } .box { margin-top: 0; } }
  .demo-note { display: flex; max-inline-size: calc(var(--measure) + 22px); align-items: flex-start; gap: var(--space-2); margin-top: var(--space-4); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .demo-note > :global(svg) {
    flex-shrink: 0;
    margin-top: 3px; /* grid-ok: the 14 px icon centred on the 20 px first line */
    color: var(--text-tertiary);
  }
  .where { display: grid; gap: var(--space-1); }
  .another { position: relative; margin-right: auto; align-self: center; color: var(--text-primary); font-size: var(--type-base-size); line-height: var(--type-base-line); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .another:hover { text-decoration-color: currentColor; }
  .another::after { content: ''; position: absolute; inset: -12px -8px; }
  @media (max-width: 767px) { .another { flex: 0 0 100%; margin: 0 0 var(--space-1); text-align: center; } }
  .cli-wrap { margin-top: var(--space-4); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); display: grid; gap: var(--space-2); min-width: 0; }
  .cli-toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  .cli-toggle :global(svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .cli-toggle :global(svg.chev.open) { transform: rotate(90deg); }
  .cli-title, .cli-label { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .cli-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .cli-body { display: grid; gap: var(--space-3); padding-top: var(--space-1); min-width: 0; }
  .cli-block { display: grid; gap: var(--space-2); min-width: 0; }
  .cli-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2); }
  .cli-check { position: relative; display: inline-flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); cursor: pointer; width: fit-content; }
  .cli-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .cli-hint .mono, .cli-check .mono { color: var(--text-secondary); }
`;
