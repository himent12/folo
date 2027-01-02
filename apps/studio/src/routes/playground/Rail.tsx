// Playground side-column & mobile controls: Rail, SidePanels, PhoneDetails, ModelPickers, sliders, DisplayToggles, Swatch.
import ArrowDownToLine from '$icons/arrow-down-to-line';
import ArrowLeftRight from '$icons/arrow-left-right';
import ArrowUp from '$icons/arrow-up';
import ArrowUpRight from '$icons/arrow-up-right';
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import RotateCcw from '$icons/rotate-ccw';
import Upload from '$icons/upload';
import X from '$icons/x';
import { bindable, computed, createUniqueId, css, effect, For, signal, type Signal } from 'fw';
import type { Model, Prediction } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import { ms } from '$lib/format';
import { href } from '$lib/router';
import type { ModelChoice } from '$lib/scoreSummary';
import { downloadText, safeFilename, toJson } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select, { type SelectOption } from '$lib/ui/Select';
import Slider from '$lib/ui/Slider';
import { toast } from '$lib/ui/toast';
import { tooltip } from '$lib/ui/tooltip';
import {
  exportThresholdsJson, formatConfThreshold, parseThresholdsJson, perClassConfCount, perClassConfKey, roundConf,
  type PerClassConfMap,
} from './perClassConf';
import { DEFAULTS, type RunOn, type Source } from './predict';
import type { CompareViewMode } from './useCompare';

const NMS_TIP = 'Non-max suppression: a lower-scoring box of the same class is dropped when it overlaps a kept one by more than this.';
const CONF_HINT = 'Hide boxes scored below this.', IOU_HINT = 'Suppress same-class overlaps above this.', MAX_HINT = 'Keep at most this many boxes.';
const round = (v: number) => String(Math.round(v));
const VIEW_MODES: { value: CompareViewMode; label: string }[] = [{ value: 'side-by-side', label: 'Side by side' }, { value: 'split', label: 'Split' }];
const STACKED_MODES = VIEW_MODES.map((m) => (m.value === 'side-by-side' ? { ...m, label: 'Stacked' } : m));

/** Small square class color swatch. */
export function Swatch(props: { color: string }) { return <span class="sw" style:background={props.color} aria-hidden="true"></span>; }

/** Collapsible section header button with animated chevron, title, and optional trailing badge. */
export function DisclosureToggle(props: { open: boolean; title: string; onToggle: () => void; toggleClass: string; titleClass: string; badge?: () => JSX.Element }) {
  return (
    <button type="button" class={`disc-toggle ${props.toggleClass}`} aria-expanded={props.open} onclick={props.onToggle}>
      <ChevronRight size={14} class={props.open ? 'chev open' : 'chev'} aria-hidden="true" />
      <span class={props.titleClass}>{props.title}</span>
      {props.badge?.()}
    </button>
  );
}

const noNms = (inline?: boolean) => <p class="no-nms" class:inline={!!inline}><span>Overlap (IoU)</span><span class="faint">Not used · end-to-end model</span></p>;

interface SliderValues { conf?: number; iou?: number; onIouEdit?: () => void; maxDet?: number }

export function SecondarySliders(props: SliderValues & { inline: boolean; o2o?: boolean }) {
  const iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      {props.o2o ? noNms(props.inline) : <div title={NMS_TIP}><Slider id={props.inline ? 'pg-iou-quick' : 'pg-iou'} inline={props.inline} label="Overlap (IoU)" bind:value={iou} oninput={props.onIouEdit} min={0.05} max={0.95} step={0.05} hint={IOU_HINT} /></div>}
      <Slider inline={props.inline} label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} hint={MAX_HINT} />
    </>
  );
}

export function RailThresholds(props: SliderValues & { o2o: boolean; perClassThresholds?: (() => JSX.Element) | null }) {
  const conf = bindable(props, 'conf', DEFAULTS.conf), iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <>
      <div class="r-sliders">
        <span use:tooltip={CONF_HINT}><Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} /></span>
        {props.o2o ? noNms(false) : <span use:tooltip={`${IOU_HINT} ${NMS_TIP}`}><Slider id="pg-iou" label="Overlap (IoU)" bind:value={iou} oninput={props.onIouEdit} min={0.05} max={0.95} step={0.05} /></span>}
        <span use:tooltip={MAX_HINT}><Slider label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} /></span>
      </div>
      {props.perClassThresholds?.()}
    </>
  );
}

export function MoreBody(props: SliderValues & { tablet: boolean; o2o?: boolean; toggles: () => JSX.Element; perClassThresholds?: (() => JSX.Element) | null; inferenceOptions?: (() => JSX.Element) | null }) {
  const conf = bindable(props, 'conf', DEFAULTS.conf), iou = bindable(props, 'iou', DEFAULTS.iou), maxDet = bindable(props, 'maxDet', DEFAULTS.maxDet);
  return (
    <div class="sheet-body">
      <div class="more-sliders">
        {props.tablet ? (
          <>{props.o2o ? noNms(true) : null}<Slider inline label="Max detections" bind:value={maxDet} min={1} max={300} step={1} format={round} /></>
        ) : (
          <><Slider inline label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} /><SecondarySliders inline o2o={props.o2o} bind:iou={iou} onIouEdit={props.onIouEdit} bind:maxDet={maxDet} /></>
        )}
      </div>
      {props.perClassThresholds?.()}
      {props.inferenceOptions?.()}
      <div class="more-toggles">{props.toggles()}</div>
    </div>
  );
}

export function DisplayToggles(props: { labels?: boolean; scores?: boolean; truth?: boolean; dataset: boolean }) {
  const labels = bindable(props, 'labels', true), scores = bindable(props, 'scores', true), truth = bindable(props, 'truth', false);
  const toggle = (label: string, sig: Signal<boolean>) => (
    <button type="button" class="tog" class:on={sig.get()} aria-pressed={sig.get()} onclick={() => sig.set(!sig.peek())}>
      <span class="tog-box" aria-hidden="true">{sig.get() ? <Check size={10} strokeWidth={3} /> : null}</span>
      {label}
    </button>
  );
  return <>{toggle('Labels', labels)}{toggle('Scores', scores)}{props.dataset ? toggle('Ground truth', truth) : null}</>;
}

// Separate component so reactive model/meta props update the existing <Select> in place without dropping focus.
function CompareSide(p: {
  badge: 'A' | 'B'; label: string; id: string | null; model: Model | null; meta: string | null;
  options: SelectOption<string>[]; backendOptions: { value: RunOn; label: string; disabled?: boolean; tip?: string }[];
  choose: (v: string) => void; runOn: Signal<RunOn>; browserOff: string | null; swapDisabled?: boolean; swapModels?: () => void;
}) {
  return (
    <div class="ab-side">
      <div class="ab-head">
        <span class="ab-tag" class:b={p.badge === 'B'}>{p.badge}</span>
        <span class="ab-label">{p.label}</span>
        {p.badge === 'A' ? (
          <span class="ab-swap" use:tooltip={'Swap Model A and Model B'}>
            <Button size="sm" variant="ghost" icon={ArrowLeftRight} aria-label="Swap Model A and Model B" disabled={p.swapDisabled} onclick={p.swapModels}>Swap</Button>
          </span>
        ) : null}
      </div>
      <div class="ab-row">
        <Select label={p.label} value={p.id ?? ''} options={p.options} onchange={p.choose} describedby={p.model ? `compare-meta-${p.badge}` : undefined} />
        {p.model ? <Button icon={ArrowUpRight} href={href(`/models/${p.model.id}`)} aria-label={`Open ${p.model.name}`} /> : null}
      </div>
      {p.model ? <p class="pick-meta num" id={`compare-meta-${p.badge}`}>{p.meta ?? 'Not evaluated'}</p> : null}
      {p.browserOff ? null : <div class="ab-runon" role="group" aria-label={`${p.label} run on`}><Segmented label={`Run ${p.label} on`} size="sm" bind:value={p.runOn} options={p.backendOptions} /></div>}
    </div>
  );
}

export function ModelPickers(props: {
  compare: boolean; inRail: boolean; phone?: boolean; compact?: boolean; ranked: Model[]; choices: ModelChoice<Model>[];
  modelAId: string | null; modelBId: string | null; modelA: Model | null; modelB: Model | null;
  metaA: string | null; metaB: string | null; chooseModelA: (id: string) => void; chooseModelB: (id: string) => void;
  swapModels: () => void; runOnA: Signal<RunOn>; runOnB: Signal<RunOn>; compareView: Signal<CompareViewMode>;
  webgpu: boolean; browserOff: string | null; runOnNote: string | null;
}) {
  const expanded = signal(false), compact = computed(() => !!props.compact && !!props.modelA && !!props.modelB);
  const layout = () => <Segmented label="Compare layout" size="sm" bind:value={props.compareView} options={props.phone ? STACKED_MODES : VIEW_MODES} />;
  const options = computed(() => props.choices.map((c) => ({ value: c.model.id, label: c.label, group: c.group, short: c.short })));
  const backendOptions = computed(() => [
    { value: 'server' as const, label: 'Server' },
    { value: 'webgpu' as const, label: 'WebGPU', disabled: !props.webgpu, tip: 'No WebGPU in this browser' },
    { value: 'cpu' as const, label: 'CPU' },
  ]);

  return (
    <>
      {props.compare ? (
        <div class={props.inRail ? 'ab-rail' : 'ab-tools'} class:compact={compact.get()}>
          {compact.get() ? (
            <div class="ab-view">
              <Button variant="ghost" aria-expanded={expanded.get()} aria-controls="compare-models" iconRight={ChevronRight} onclick={() => expanded.set((v) => !v)}>Models</Button>
              {layout()}
            </div>
          ) : null}
          <div id="compare-models" class="ab-sides" hidden={compact.get() && !expanded.get()}>
            <CompareSide badge="A" label="Model A" id={props.modelAId} model={props.modelA} meta={props.metaA} options={options.get()} backendOptions={backendOptions.get()} choose={props.chooseModelA} runOn={props.runOnA} browserOff={props.browserOff} swapDisabled={props.modelAId === props.modelBId && props.runOnA.get() === props.runOnB.get()} swapModels={props.swapModels} />
            <CompareSide badge="B" label="Model B" id={props.modelBId} model={props.modelB} meta={props.metaB} options={options.get()} backendOptions={backendOptions.get()} choose={props.chooseModelB} runOn={props.runOnB} browserOff={props.browserOff} />
          </div>
          {compact.get() ? null : <div class="ab-view"><span class="ab-label">Layout</span>{layout()}</div>}
        </div>
      ) : (
        <div class={props.inRail ? 'pg-rail' : 'pg-tools'}>
          {props.ranked.length ? (
            <>
              <div class="model-pick">
                <span class="pick-label">Model</span>
                <Select label="Model" value={props.modelAId ?? ''} options={options.get()} onchange={props.chooseModelA} describedby={props.modelA ? 'model-meta' : undefined} />
                {props.modelA ? <Button icon={ArrowUpRight} href={href(`/models/${props.modelA.id}`)} aria-label={`Open ${props.modelA.name}`} /> : null}
                {props.modelA ? <p class="pick-meta num" id="model-meta">{props.metaA ?? 'Not evaluated'}</p> : null}
              </div>
              {props.browserOff ? null : (
                <div class="runon" role="group" aria-label="Run on" aria-describedby={props.runOnNote ? 'runon-note' : undefined}>
                  <span class="pick-label" aria-hidden="true">Run on</span>
                  <span class="runon-seg">
                    <Segmented label="Run the model on" size="sm" bind:value={props.runOnA} options={backendOptions.get()} />
                    {props.runOnNote ? <span class="sr-only" id="runon-note">{props.runOnNote}</span> : null}
                  </span>
                </div>
              )}
            </>
          ) : null}
        </div>
      )}
    </>
  );
}

export default function Rail(props: {
  inspecting?: { model: string; side: string | null; conf: number; perClass: boolean } | null;
  pickers: () => JSX.Element; inferenceOptions?: (() => JSX.Element) | null; thresholds: () => JSX.Element;
  resetButton: () => JSX.Element; toggles: (() => JSX.Element) | null; compareSummary?: (() => JSX.Element) | null;
  detections: () => JSX.Element; timing: () => JSX.Element; where: string | null;
}) {
  return (
    <aside class="rail" class:inspecting={!!props.inspecting} aria-label="Model and results" data-scrolls>
      <section class="sec" aria-label="Model">{props.pickers}</section>
      {props.inferenceOptions ? <section class="sec inf" aria-label="Inference options">{props.inferenceOptions}</section> : null}
      <section class="sec" aria-labelledby="pg-thresholds">
        <div class="sec-head"><h2 id="pg-thresholds">Thresholds</h2>{props.resetButton}</div>
        {props.thresholds}
      </section>
      {props.toggles ? <section class="sec show" role="group" aria-label="Show on the image">{props.toggles}</section> : null}
      {props.compareSummary ? <section class="sec" aria-labelledby="pg-compare-summary"><div class="sec-head"><h2 id="pg-compare-summary">A/B Summary</h2></div>{props.compareSummary}</section> : null}
      {props.inspecting ? (
        <button class="inspect-bar num" type="button" title="Back to model settings"
          onclick={(e) => {
            const rail = e.currentTarget.closest('aside')!; rail.scrollTop = 0;
            const fields = rail.querySelectorAll<HTMLSelectElement>('section:first-child select');
            (fields[props.inspecting?.side === 'B' ? 1 : 0] ?? fields[0])?.focus({ preventScroll: true });
          }}>
          {props.inspecting.side ? <b>{props.inspecting.side}</b> : null}
          <span class="truncate">{props.inspecting.model}</span>
          <span class="conf">{props.inspecting.perClass ? 'Per class' : 'Conf ≥ ' + formatConfThreshold(props.inspecting.conf)}</span>
          <ArrowUp size={14} aria-hidden="true" />
          <span class="sr-only">Back to model settings</span>
        </button>
      ) : null}
      <section class="sec det">{props.detections}</section>
      <section class="sec" aria-labelledby="pg-timing">
        <div class="sec-head"><h2 id="pg-timing">Timing{props.where ? <span class="meta">{props.where}</span> : null}</h2></div>
        {props.timing}
      </section>
    </aside>
  );
}

export function SidePanels(props: {
  source: Source | null; result: { boxes: Prediction['boxes']; ms: number } | null; counts: [number, number][];
  pred: Prediction | null; where: string; conf?: number; resetButton: () => JSX.Element;
  secondarySliders: (inline: boolean) => JSX.Element; perClassThresholds?: (() => JSX.Element) | null;
  inferenceOptions?: (() => JSX.Element) | null; displayToggles: () => JSX.Element; showAllButton: () => JSX.Element;
  classList: () => JSX.Element; timingBody: () => JSX.Element;
}) {
  const conf = bindable(props, 'conf', 0);
  return (
    <div class="aside" class:tucked={!!props.source}>
      <div class="thresholds">
        <Panel title="Thresholds" divided actions={props.resetButton}>
          <div class="sliders"><Slider label="Confidence" bind:value={conf} min={0} max={1} step={0.01} format={formatConfThreshold} hint={CONF_HINT} />{props.secondarySliders(false)}</div>
          {props.perClassThresholds?.()}
          {props.inferenceOptions?.()}
          {props.source ? <div class="show" role="group" aria-label="Show on the image">{props.displayToggles}</div> : null}
        </Panel>
      </div>
      <div class="classes"><Panel title="Classes" meta={props.result ? `${props.counts.length} found` : undefined} divided actions={props.showAllButton}>{props.classList}</Panel></div>
      <div class="timing"><Panel title="Timing" meta={props.pred ? props.where : undefined} divided>{props.timingBody}</Panel></div>
    </div>
  );
}

export function PhoneDetails(props: {
  result: { boxes: Prediction['boxes']; ms: number } | null; counts: [number, number][]; hidden: Set<number>;
  pred: Prediction | null; where: string; timingMeta?: string | null; showAllButton: () => JSX.Element;
  classList: () => JSX.Element; timingBody: () => JSX.Element;
}) {
  const timingSummary = () =>
    props.timingMeta !== undefined ? props.timingMeta : props.pred ? (props.where ? `${ms(props.pred.timing.total_ms)} · ${props.where}` : ms(props.pred.timing.total_ms)) : null;

  return (
    <div class="discs">
      <details class="disc">
        <summary>
          <ChevronRight size={14} aria-hidden="true" /><span class="disc-title">Classes</span>
          {props.result ? <span class="disc-meta num">{props.counts.length} found{props.hidden.size ? ` · ${props.hidden.size} hidden` : ''}</span> : null}
        </summary>
        <div class="disc-body">{props.hidden.size ? <div class="disc-act">{props.showAllButton}</div> : null}{props.classList}</div>
      </details>
      <details class="disc">
        <summary><ChevronRight size={14} aria-hidden="true" /><span class="disc-title">Timing</span>{timingSummary() ? <span class="disc-meta num">{timingSummary()}</span> : null}</summary>
        <div class="disc-body">{props.timingBody}</div>
      </details>
    </div>
  );
}

export function PerClassThresholds(props: {
  classes: string[]; globalConf: number; perClassConf: PerClassConfMap; modelId?: string | null; modelName?: string | null;
  inline?: boolean; onSetClassConf: (classId: number, value: number) => void; onClearClassConf: (classId: number) => void;
  onResetAll: () => void; onImport: (res: { globalConf: number | null; perClassConf: PerClassConfMap }) => void;
}) {
  const open = signal(false), importOpen = signal(false), importText = signal('');
  const importError = signal<string | null>(null), importNote = signal<string | null>(null), filterQuery = signal('');
  const jsonInputId = `pc-json-${createUniqueId()}`;
  let fileInput!: HTMLInputElement, prevModelKey: string | null = null, prevThreshState: string | null = null, lastImported: { globalConf: number; pccKey: string } | null = null;
  const overrideCount = computed(() => perClassConfCount(props.perClassConf));
  const clearImportFeedback = () => { importNote.set(null); importError.set(null); lastImported = null; };
  effect(() => {
    const modelKey = `${props.modelId ?? ''}|${props.modelName ?? ''}|${props.classes.join('\0')}`;
    const curConf = props.globalConf, curPccKey = perClassConfKey(props.perClassConf), threshState = `${curConf}|${curPccKey}`;
    if (prevModelKey !== null && modelKey !== prevModelKey) clearImportFeedback();
    else if (prevThreshState !== null && threshState !== prevThreshState) {
      importError.set(null);
      if (lastImported && (Math.abs(curConf - lastImported.globalConf) > 1e-6 || curPccKey !== lastImported.pccKey)) { importNote.set(null); lastImported = null; }
    }
    prevModelKey = modelKey; prevThreshState = threshState;
  });
  const rows = computed(() => {
    const list: { id: number; name: string }[] = props.classes.map((name, id) => ({ id, name }));
    for (const k of Object.keys(props.perClassConf)) { const id = Number(k); if (Number.isInteger(id) && id >= props.classes.length) list.push({ id, name: `class ${id}` }); }
    list.sort((a, b) => a.id - b.id);
    const q = filterQuery.get().trim().toLowerCase();
    return q ? list.filter((r) => r.name.toLowerCase().includes(q) || String(r.id) === q) : list;
  });
  function applyImportText(raw: string) {
    const parsed = parseThresholdsJson(raw, props.classes);
    if (!parsed.ok) { importError.set(parsed.error); importNote.set(null); return; }
    importError.set(null); lastImported = { globalConf: parsed.globalConf ?? props.globalConf, pccKey: perClassConfKey(parsed.perClassConf) };
    props.onImport({ globalConf: parsed.globalConf, perClassConf: parsed.perClassConf });
    importOpen.set(false); importText.set('');
    const parts = [...(parsed.globalConf !== null ? [`global ${formatConfThreshold(parsed.globalConf)}`] : []), `${parsed.appliedCount} ${parsed.appliedCount === 1 ? 'class override' : 'class overrides'}`];
    const note = parsed.warnings.length ? `${parts.join(', ')} (${parsed.warnings[0]})` : parts.join(', ');
    importNote.set(`Applied ${note}.`); toast.success('Thresholds imported', `Applied ${note}.`, undefined, { key: 'playground-thresholds' });
  }
  async function onPickFile(e: Event) {
    const input = e.currentTarget as HTMLInputElement, f = input.files?.[0]; input.value = '';
    if (!f) return;
    try { const text = await f.text(); importText.set(text); applyImportText(text); } catch { importError.set(`Could not read "${f.name}".`); }
  }
  function onExportJson() {
    const payload = exportThresholdsJson(props.globalConf, props.perClassConf, props.classes);
    if (downloadText(toJson(payload), safeFilename(`thresholds-${props.modelName || 'playground'}`, 'json'), 'application/json;charset=utf-8', 'playground-thresholds')) {
      const n = payload.per_class.length;
      toast.success('Thresholds exported', `Saved global ${formatConfThreshold(payload.global.best_conf)} and ${n} ${n === 1 ? 'class override' : 'class overrides'}.`, undefined, { key: 'playground-thresholds' });
    }
  }
  const overrideText = (classId: number) => (Object.prototype.hasOwnProperty.call(props.perClassConf, classId) ? String(props.perClassConf[classId]!) : '');
  function syncNumInput(classId: number, el: HTMLInputElement) {
    const canonical = overrideText(classId);
    if (el.validity?.badInput || el.value !== canonical) { if (el.validity?.badInput && canonical === '') el.value = '0'; el.value = canonical; }
  }
  function onNumCommit(classId: number, el: HTMLInputElement) {
    if (el.validity?.badInput) return syncNumInput(classId, el);
    const trimmed = el.value.trim();
    if (!trimmed) { clearImportFeedback(); props.onClearClassConf(classId); return syncNumInput(classId, el); }
    const v = Number(trimmed);
    if (Number.isFinite(v)) { clearImportFeedback(); props.onSetClassConf(classId, roundConf(v)); }
    syncNumInput(classId, el);
  }
  return (
    <div class="pc-root" class:inline={!!props.inline} data-per-class-thresholds>
      <input ref={(el) => (fileInput = el)} type="file" accept=".json,application/json" class="sr-only" tabindex={-1} aria-hidden="true" onchange={(e) => void onPickFile(e)} />
      <DisclosureToggle open={open.get()} toggleClass="pc-toggle" titleClass="pc-title" title="Per-class thresholds" onToggle={() => open.set(!open.peek())} badge={() => <span class="pc-badge num" class:active={overrideCount.get() > 0} data-per-class-badge>{overrideCount.get() > 0 ? `${overrideCount.get()} ${overrideCount.get() === 1 ? 'override' : 'overrides'}` : 'Default'}</span>} />
      {open.get() ? (
        <div class="pc-body">
          <div class="pc-actions">
            <Button size="sm" variant="ghost" icon={Upload} data-per-class-import-btn onclick={() => { importOpen.set(!importOpen.peek()); importError.set(null); }}>Import JSON</Button>
            <Button size="sm" variant="ghost" icon={ArrowDownToLine} data-per-class-export-btn onclick={onExportJson}>Export JSON</Button>
            <Button size="sm" variant="ghost" icon={RotateCcw} data-per-class-reset-all disabled={overrideCount.get() === 0} onclick={() => { props.onResetAll(); clearImportFeedback(); }}>Reset all</Button>
          </div>
          {importOpen.get() ? (
            <div class="pc-import" data-per-class-import>
              <label class="sr-only" for={jsonInputId}>Threshold calibration JSON</label>
              <textarea id={jsonInputId} class="pc-textarea mono" rows={4} placeholder={'{"global":{"best_conf":0.35},"per_class":[{"class":0,"best_conf":0.5}]}\nor {"person": 0.4, "0": 0.6}'} value={importText.get()} oninput={(e) => { importText.set((e.currentTarget as HTMLTextAreaElement).value); importError.set(null); }} />
              {importError.get() ? <p class="pc-err" role="alert" data-per-class-error>{importError.get()}</p> : null}
              <div class="pc-import-row">
                <Button size="sm" variant="primary" data-per-class-apply onclick={() => applyImportText(importText.peek())}>Apply</Button>
                <Button size="sm" variant="ghost" onclick={() => fileInput.click()}>Upload .json</Button>
                <Button size="sm" variant="ghost" onclick={() => { importOpen.set(false); importError.set(null); }}>Cancel</Button>
              </div>
            </div>
          ) : null}
          {importNote.get() ? <p class="pc-note" role="status" data-per-class-status>{importNote.get()}</p> : null}
          {props.classes.length > 8 ? <input type="search" class="pc-search" placeholder={`Filter ${props.classes.length} classes…`} aria-label="Filter classes" value={filterQuery.get()} oninput={(e) => filterQuery.set((e.currentTarget as HTMLInputElement).value)} /> : null}
          {rows.get().length === 0 ? <p class="pc-empty">{props.classes.length === 0 ? 'Select a model to customize class thresholds.' : 'No matching classes.'}</p> : (
            <ul class="pc-list" aria-label="Per-class confidence overrides">
              <For each={rows.get()} key={(r) => r.id}>{(r) => {
                const id = () => r().id, name = () => r().name, hasOv = () => Object.prototype.hasOwnProperty.call(props.perClassConf, id()), eff = () => (hasOv() ? props.perClassConf[id()]! : props.globalConf);
                return (
                  <li class="pc-row" class:overridden={hasOv()} data-class-threshold-row={id()}>
                    <span class="pc-class"><Swatch color={classColor(id())} /><span class="pc-name truncate" title={name()}>{name()}</span></span>
                    <input type="range" class="pc-range" min={0} max={1} step={0.01} aria-label={`${name()} confidence slider`} value={String(eff())} oninput={(e) => { clearImportFeedback(); props.onSetClassConf(id(), roundConf(Number((e.currentTarget as HTMLInputElement).value))); }} />
                    <input type="number" class="pc-num num" min={0} max={1} step="any" aria-label={`${name()} confidence threshold`} placeholder={formatConfThreshold(props.globalConf)} value={overrideText(id())} onchange={(e) => onNumCommit(id(), e.currentTarget as HTMLInputElement)} onblur={(e) => syncNumInput(id(), e.currentTarget as HTMLInputElement)} />
                    <button type="button" class="pc-clear" disabled={!hasOv()} aria-label={`Reset ${name()} threshold`} title={hasOv() ? `Reset to global (${formatConfThreshold(props.globalConf)})` : 'Using global confidence'} onclick={() => { clearImportFeedback(); props.onClearClassConf(id()); }}><X size={12} strokeWidth={2} aria-hidden="true" /></button>
                  </li>
                );
              }}</For>
            </ul>
          )}
        </div>
      ) : null}
    </div>
  );
}

css`
  .pc-root { display: grid; gap: var(--space-2); margin-top: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); min-width: 0; }
  .pc-root :global(.pc-title) { font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .pc-root :global(.pc-toggle:hover .pc-title) { color: var(--text-primary); }
  .pc-badge { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .pc-badge.active { padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-weight: var(--weight-medium); }
  .pc-body, .pc-import { display: grid; gap: var(--space-2); min-width: 0; }
  .pc-actions, .pc-import-row { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1); }
  .pc-actions { margin-left: calc(-1 * var(--space-2)); }
  .pc-import { padding: var(--space-2); border: 1px solid var(--line-subtle); border-radius: var(--radius-md); background: var(--bg-inset); }
  .pc-textarea { width: 100%; min-height: 76px; padding: var(--space-2); border: 1px solid var(--line-default); border-radius: var(--radius-sm); background: var(--bg-panel); color: var(--text-primary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); resize: vertical; }
  .pc-err, .pc-note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .pc-err { color: var(--danger-text); }
  .pc-search { width: 100%; height: var(--control-sm); padding: 0 var(--space-2); border: 1px solid var(--line-default); border-radius: var(--radius-sm); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); }
  .pc-empty { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .pc-list { display: grid; gap: var(--space-1); max-height: 220px; overflow-y: auto; overscroll-behavior: contain; min-width: 0; }
  .pc-row { display: grid; grid-template-columns: minmax(0, 1fr) 64px 56px 24px; align-items: center; gap: var(--space-2); min-height: 28px; }
  .pc-class { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .pc-name { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .pc-row.overridden .pc-name { color: var(--text-primary); font-weight: var(--weight-medium); }
  .pc-range { width: 100%; margin: 0; accent-color: var(--accent-solid); cursor: pointer; }
  .pc-num { width: 100%; height: 24px; padding: 0 var(--space-1); border: 1px solid var(--line-default); border-radius: var(--radius-sm); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); text-align: right; }
  .pc-row.overridden .pc-num { border-color: var(--accent-solid); }
  .pc-clear { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .pc-clear:not(:disabled):hover { background: var(--bg-hover); color: var(--text-primary); }
  .pc-clear:disabled { opacity: 0.25; cursor: default; }
  @media (pointer: coarse) { .pc-textarea, .pc-search, .pc-num { font-size: var(--type-lg-size); } .pc-num, .pc-search { min-height: 44px; } .pc-clear { width: 44px; height: 44px; } .pc-row { grid-template-columns: minmax(0, 1fr) 64px 64px 44px; min-height: 44px; } }
  :global([data-theme='light']) .sw { box-shadow: inset 0 0 0 1px #0a0e1433; }
  :global(.disc-toggle) { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  :global(.disc-toggle svg.chev), .disc summary :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  :global(.disc-toggle svg.chev.open), .disc[open] summary :global(svg) { transform: rotate(90deg); }
  .r-sliders, .pg-rail, .ab-rail { display: grid; gap: var(--space-4); }
  .r-sliders > span { display: block; }
  .r-sliders :global(output.val), .sliders :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  .no-nms { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .no-nms.inline { align-items: center; min-height: 44px; }
  .sheet-body { overflow-y: auto; overscroll-behavior: contain; padding: 0 var(--space-4) var(--space-3); }
  .more-sliders :global(.slider.inline) { grid-template-columns: 112px minmax(0, 1fr) 48px; min-height: 44px; }
  .more-toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; min-height: 44px; margin-left: calc(-1 * var(--space-2)); }
  .tog { display: inline-flex; align-items: center; gap: 6px; height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .tog:hover { background: var(--bg-hover); color: var(--text-primary); }
  .tog-box { display: grid; place-items: center; width: 12px; height: 12px; border-radius: 3px; box-shadow: inset 0 0 0 1px var(--line-control); }
  .tog.on .tog-box { background: var(--text-primary); color: var(--text-inverse); box-shadow: none; }
  :global(.show) .tog:first-child { margin-left: calc(-1 * var(--space-2)); }
  .model-pick { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: var(--space-1) var(--space-2); width: 400px; }
  .pick-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); text-wrap: pretty; }
  .model-pick .pick-meta { grid-column: 2 / -1; }
  .pg-tools { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-6); }
  .pg-tools .model-pick { flex: 1 1 320px; width: auto; min-width: 0; }
  .pg-tools .runon { flex-wrap: wrap; row-gap: var(--space-1); }
  .pg-tools .runon-seg { display: contents; }
  .model-pick :global(.select), .ab-row :global(.select) { min-width: 0; }
  .pg-rail .model-pick { grid-template-columns: minmax(0, 1fr) auto; width: auto; }
  .pg-rail .model-pick .pick-label, .pg-rail .model-pick .pick-meta { grid-column: 1 / -1; }
  .pg-rail .runon { flex-direction: column; align-items: stretch; gap: var(--space-1); }
  .pg-rail .runon-seg { display: grid; }
  .pg-rail .pick-label { color: var(--text-secondary); }
  .runon { display: flex; align-items: center; gap: var(--space-2); }
  .model-pick + .runon { align-self: flex-start; min-height: var(--control-md); }
  .pick-label { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .runon-seg { display: flex; }
  .ab-sides { display: grid; gap: var(--space-3); }
  .ab-sides[hidden] { display: none; }
  .ab-side { display: grid; gap: var(--space-1); min-width: 0; }
  .ab-head { display: flex; align-items: center; gap: var(--space-2); min-height: 24px; }
  .ab-tag { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: var(--radius-xs); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); flex-shrink: 0; }
  .ab-tag.b { background: var(--info-muted); color: var(--info-text); }
  .ab-label { color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .ab-swap { margin-left: auto; display: inline-flex; }
  .ab-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); }
  .ab-runon { display: flex; margin-top: 2px; }
  .ab-view { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .ab-tools { display: grid; gap: var(--space-3); padding: var(--space-3) var(--space-4); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .ab-tools .ab-sides { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .rail { display: flex; flex-direction: column; max-height: var(--fit-h); overflow-y: auto; overscroll-behavior: contain; scroll-padding-block: var(--space-4); --control-md: var(--control-lg); background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .rail.inspecting { scroll-padding-top: 48px; }
  .inspect-bar { position: sticky; top: 0; z-index: 3; flex: none; display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: 36px; padding: var(--space-1) var(--space-4); background: var(--bg-raised); border-block: 1px solid var(--line-subtle); color: var(--text-primary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .inspect-bar:focus-visible, .disc summary:focus-visible { outline-offset: -2px; }
  .inspect-bar .conf { margin-left: auto; color: var(--text-secondary); white-space: nowrap; font-weight: var(--weight-regular); }
  .tog.on, .inspect-bar:hover .conf { color: var(--text-primary); }
  @media (pointer: coarse) { .inspect-bar, .ab-swap :global(.btn), :global(.more-toggles) .tog { min-height: 44px; } }
  .sec { padding: var(--space-4); }
  .sec + .sec { border-top: 1px solid var(--line-subtle); }
  .sec.det { padding: 0 0 var(--space-4); }
  .sec.show { display: flex; flex-wrap: wrap; gap: 2px; padding: var(--space-2) var(--space-4); }
  .sec.inf { padding: var(--space-3) var(--space-4); }
  .sec-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); min-height: var(--control-sm); margin: calc(-1 * var(--space-1)) 0 var(--space-3); }
  .rail h2 { display: flex; align-items: baseline; gap: var(--space-2); font-size: var(--type-base-size); line-height: var(--type-base-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .meta { font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .aside { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); min-width: 0; }
  .aside .show { display: flex; flex-wrap: wrap; gap: 2px; margin-top: var(--space-4); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .sliders { display: grid; gap: var(--space-5); }
  .discs { display: grid; gap: var(--space-2); order: 3; }
  .disc { border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .disc summary { display: flex; align-items: center; gap: var(--space-2); min-height: 44px; padding: 0 var(--space-4); list-style: none; cursor: pointer; border-radius: inherit; }
  .disc-title { font-weight: var(--weight-medium); }
  .disc-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .disc-body { padding: 0 var(--space-4) var(--space-4); }
  .disc-act { display: flex; justify-content: flex-end; margin-bottom: var(--space-1); }
  @media (max-width: 1023px) { .pg-tools { margin-top: calc(-1 * var(--space-1)); } .aside { display: contents; } .thresholds { order: 2; } .classes { order: 4; } .timing { order: 5; } }
  @media (min-width: 768px) and (max-width: 1023px) {
    .aside { order: 2; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-template-rows: auto 1fr; gap: var(--space-4); }
    .thresholds { grid-row: span 2; display: grid; }
    .timing { align-self: start; }
    .aside.tucked .thresholds { display: none; }
    .aside.tucked { grid-template-rows: auto; }
    .aside.tucked .classes, .aside.tucked .timing { display: grid; align-self: stretch; }
  }
  @media (max-width: 767px) {
    .pg-tools { flex-direction: column; align-items: stretch; gap: var(--space-2); margin-top: 0; }
    .pg-tools .model-pick { flex: none; }
    .pg-tools .runon { justify-content: space-between; }
    .ab-tools { padding: var(--space-3); }
    .ab-tools.compact { padding: var(--space-1) var(--space-2); }
    .ab-tools.compact .ab-view { padding-top: 0; border: 0; }
    .ab-tools.compact .ab-sides { padding: 0 var(--space-1) var(--space-2); }
    .ab-view :global(.btn) { min-height: 44px; }
    .ab-view :global(.btn[aria-expanded='true'] svg) { transform: rotate(90deg); }
    .ab-tools .ab-sides { grid-template-columns: minmax(0, 1fr); gap: var(--space-3); }
    .aside.tucked { display: none; }
  }
`;
