// Inference preset selector, effective-settings readout, and live device/model latency-budget profiler for Playground.
import ChevronRight from '$icons/chevron-right';
import { computed, css, effect, For, onCleanup, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { EffectiveInference, InferencePreset, InferenceProfileReport, PresetProfileEntry } from '$lib/api/types';
import { ms } from '$lib/format';
import {
  effectiveSummary, INFERENCE_PRESET_OPTIONS, inferencePresetLabel, normalizeBrowserPrecision,
  type BrowserEngine, type BrowserPrecision,
} from '$lib/inference/browser';
import Button from '$lib/ui/Button';
import Segmented from '$lib/ui/Segmented';
import { errorDetail } from '$lib/ui/toast';
import { browserWeightsFormat, imageBlob, sourceImageKey, type RunOn, type Source } from './predict';

export interface PresetProfilerInput {
  modelId: () => string | null;
  source: () => Source | null;
  runOn: () => RunOn;
  compareRunOn?: () => RunOn | null;
  localWeights: () => Map<string, File>;
  precision: () => BrowserPrecision;
  iouOverride: () => number | null;
  sliderIou: () => number;
  enhanced: () => boolean;
  streaming?: () => boolean;
  resetIou: () => void;
  setPreset: (p: InferencePreset) => void;
  engine: BrowserEngine;
  serverPresets: () => boolean;
  serverProfile: () => boolean;
  browserOff: () => string | null;
}

export interface PresetAvailability {
  presets: boolean;
  profile: boolean;
  presetsNote: string | null;
  profileNote: string | null;
}

export function resolvePresetAvailability(opts: {
  runOn: RunOn; isMock: boolean; serverPresets: boolean; serverProfile: boolean;
  browserOff: boolean; wasmProfile: boolean | null;
}): PresetAvailability {
  if (opts.runOn === 'server' || opts.isMock) {
    const presets = opts.serverPresets;
    const profile = opts.serverProfile;
    return {
      presets, profile,
      presetsNote: presets ? null : opts.browserOff
        ? 'This server does not advertise inference presets (inference_presets); running legacy plain NMS.'
        : 'This server does not advertise inference presets. Switch Run on to WebGPU or CPU, or upgrade folo serve.',
      profileNote: profile ? null : opts.browserOff
        ? 'This server does not support preset profiling (inference_profile).'
        : 'This server does not support preset profiling. Switch Run on to WebGPU or CPU, or upgrade folo serve.',
    };
  }
  if (opts.browserOff) {
    return { presets: false, profile: false, presetsNote: 'In-browser runtime is not available.', profileNote: 'In-browser runtime is not available.' };
  }
  const profile = opts.wasmProfile !== false;
  return {
    presets: profile, profile, presetsNote: profile ? null : 'This browser WASM build lacks presets. Running legacy plain NMS.',
    profileNote: profile ? null : 'This browser WASM build lacks FoloDetector.profile. Rebuild folo-wasm to enable profiling.',
  };
}

export function parseBudgetMs(raw: string): { value: number | undefined; error: string | null } {
  const trimmed = raw.trim();
  if (!trimmed) return { value: undefined, error: null };
  const n = Number(trimmed);
  if (!Number.isFinite(n) || n <= 0) return { value: undefined, error: 'Latency budget must be a positive number in milliseconds.' };
  return { value: n, error: null };
}

function simulateBrowserProfile(report: InferenceProfileReport, backend: 'webgpu' | 'cpu'): InferenceProfileReport {
  const mult = backend === 'webgpu' ? 1.45 : 8.5;
  const presets: PresetProfileEntry[] = report.presets.map((e) => {
    const median_ms = Number((e.median_ms * mult).toFixed(2));
    return {
      ...e, median_ms, p90_ms: Number((e.p90_ms * mult).toFixed(2)), p95_ms: Number((e.p95_ms * mult).toFixed(2)),
      min_ms: Number((e.min_ms * mult).toFixed(2)), max_ms: Number((e.max_ms * mult).toFixed(2)),
      preprocess_ms: Number((e.preprocess_ms * mult).toFixed(2)), inference_ms: Number((e.inference_ms * mult).toFixed(2)),
      postprocess_ms: Number((e.postprocess_ms * mult).toFixed(2)),
      meets_budget: report.budget_ms != null ? median_ms <= report.budget_ms : null,
    };
  });
  const budget = report.budget_ms ?? null;
  let recommended: InferencePreset = report.recommended;
  let meets_budget = report.meets_budget ?? null;
  let reason = `Balanced is the checkpoint-aware default (${presets.map((e) => `${e.preset} ${e.median_ms.toFixed(2)} ms`).join(', ')}). Set a budget to select by latency.`;
  if (budget !== null) {
    const bStr = budget >= 1 ? budget.toFixed(1) : budget >= 0.05 ? budget.toFixed(2) : String(budget);
    const sameExec = (a: PresetProfileEntry, b: PresetProfileEntry) =>
      a.effective.fusion === b.effective.fusion && a.effective.score === b.effective.score && a.effective.refine_edges === b.effective.refine_edges && a.effective.iou === b.effective.iou;
    const distinct = presets.filter((e, i) => !presets.slice(0, i).some((p) => sameExec(p, e)));
    const pick = [...distinct].reverse().find((e) => e.median_ms <= budget);
    if (pick) {
      recommended = pick.preset; meets_budget = true;
      reason = `${pick.preset} meets the ${bStr} ms budget (median ${pick.median_ms.toFixed(2)} ms, p90 ${pick.p90_ms.toFixed(2)} ms)`;
    } else {
      const fastest = distinct.reduce((best, cur) => (cur.median_ms < best.median_ms ? cur : best), distinct[0]!);
      recommended = fastest.preset; meets_budget = false;
      reason = `fastest measured preset (${fastest.preset}, median ${fastest.median_ms.toFixed(2)} ms) exceeds the ${bStr} ms budget`;
    }
  }
  return { ...report, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', presets, recommended, selected: report.overridden ? report.selected : recommended, meets_budget, reason };
}

export function usePresetProfiler(input: PresetProfilerInput) {
  const budget = signal('33.3');
  const running = signal(false);
  const report = signal<InferenceProfileReport | null>(null);
  const error = signal<string | null>(null);
  let activeCtrl: AbortController | null = null;
  let seq = 0;

  const cancel = () => {
    seq++;
    activeCtrl?.abort();
    activeCtrl = null;
    running.set(false);
  };
  onCleanup(cancel);

  // Invalidate synchronously so even a same-tick edit and resubmission uses only the new budget.
  const budgetText = {
    get: () => budget.get(),
    set: (text: string) => {
      if (budget.peek() === text) return;
      cancel();
      report.set(null);
      error.set(null);
      budget.set(text);
    },
  };

  const compare = computed(() => input.compareRunOn?.() ?? null);
  const availability = computed<PresetAvailability>(() => {
    const target = (runOn: RunOn) => resolvePresetAvailability({
      runOn, isMock: hub.api.mock, serverPresets: input.serverPresets(), serverProfile: input.serverProfile(),
      browserOff: !!input.browserOff(), wasmProfile: input.engine.capabilities.profile,
    });
    // The preset is shared across both panes. The probe and budget always belong to Model A.
    const a = target(input.runOn()), onB = compare.get();
    if (onB && a.presets !== target(onB).presets) {
      a.presetsNote = `Model ${a.presets ? 'B' : 'A'} uses legacy plain NMS. Presets apply only to Model ${a.presets ? 'A' : 'B'}.`;
      a.presets = true;
    }
    if (input.enhanced()) {
      a.profile = false;
      a.profileNote = 'Auto-profile measures a single pass. Switch Inference to Standard to profile.';
    } else if (input.streaming?.()) {
      a.profile = false;
      a.profileNote = 'Pause live capture before profiling so incoming frames do not interrupt the measurement.';
    }
    return a;
  });
  const cancelling = computed(() => !running.get() && input.runOn() !== 'server' && !hub.api.mock && input.engine.profiling);

  function scope() {
    const id = input.modelId(), src = input.source();
    return [id, input.runOn(), input.precision(), input.enhanced(), !!input.streaming?.(), hub.epoch, id && input.localWeights().get(id), src && sourceImageKey(src)];
  }
  let lastScope = scope();
  const changed = (a: ReturnType<typeof scope>, b: ReturnType<typeof scope>) => a.some((v, i) => v !== b[i]);
  effect(() => {
    const next = scope();
    if (changed(next, lastScope)) untrack(() => { cancel(); report.set(null); error.set(null); });
    lastScope = next;
  });

  async function run(): Promise<InferenceProfileReport | null> {
    const id = input.modelId();
    if (!id || running.peek() || cancelling.peek()) return null;
    const avail = availability.peek();
    if (!avail.profile) return null;
    report.set(null);
    const parsed = parseBudgetMs(budget.peek());
    if (parsed.error) {
      error.set(parsed.error);
      return null;
    }
    cancel();
    const mySeq = ++seq, started = scope();
    const ctrl = (activeCtrl = new AbortController());
    running.set(true);
    error.set(null);
    const on = input.runOn(), src = input.source();

    try {
      let res: InferenceProfileReport;
      if (on === 'server' || hub.api.mock) {
        if (typeof hub.api.profileModel !== 'function') throw new Error('This API client does not support preset profiling.');
        const base = await hub.api.profileModel(id, {
          ...(parsed.value !== undefined ? { budget_ms: parsed.value } : {}),
          ...(src?.kind === 'dataset' ? { dataset_id: src.ds.id, image_id: src.img.id } : {}),
        }, ctrl.signal);
        res = hub.api.mock && on !== 'server' ? simulateBrowserProfile(base, on) : base;
      } else {
        const file = input.localWeights().get(id) ?? null;
        const effPrec = normalizeBrowserPrecision(input.precision());
        const weightsFormat = browserWeightsFormat(on, effPrec);
        const stored = weightsFormat === 'stored' ? 'stored' : undefined;
        const tag = file ? null : await (stored ? hub.api.modelWeightsTag(id, ctrl.signal, stored) : hub.api.modelWeightsTag(id, ctrl.signal));
        if (ctrl.signal.aborted) return null;
        res = await input.engine.profile({
          modelId: id, file,
          download: () => (stored ? hub.api.modelWeights(id, undefined, stored) : hub.api.modelWeights(id)),
          tag, weightsFormat, backend: on, precision: effPrec,
          ...(src ? { image: () => imageBlob(src, ctrl.signal), imageKey: sourceImageKey(src) } : {}),
          options: parsed.value !== undefined ? { budgetMs: parsed.value } : undefined,
          signal: ctrl.signal,
        });
      }
      if (ctrl.signal.aborted || mySeq !== seq || changed(scope(), started)) return null;
      report.set(res);
      return res;
    } catch (e: unknown) {
      if (ctrl.signal.aborted || mySeq !== seq || changed(scope(), started)) return null;
      error.set(errorDetail(e));
      return null;
    } finally {
      if (mySeq === seq) { activeCtrl = null; running.set(false); }
    }
  }

  return {
    budgetText, running, cancelling, report, error, availability, compare, run, cancel,
    iouOverride: input.iouOverride, sliderIou: input.sliderIou, resetIou: input.resetIou,
    applyRecommended: () => { const r = report.peek(); if (r && availability.peek().profile) input.setPreset(r.recommended); },
    selectPreset: (p: InferencePreset) => input.setPreset(p),
  };
}

export type PresetProfilerController = ReturnType<typeof usePresetProfiler>;

const BUDGET_QUICK = [
  { label: '16.7 ms', value: '16.7', tip: '60 fps budget' },
  { label: '33.3 ms', value: '33.3', tip: '30 fps budget' },
  { label: '100 ms', value: '100', tip: '10 fps budget' },
] as const;

export function EffectiveSummary(props: { effective: EffectiveInference | null | undefined }) {
  const summary = computed(() => effectiveSummary(props.effective));
  return (
    <>
      {props.effective && summary.get() ? (
        <div class="eff-box" data-effective-inference>
          <p class="eff-line"><span class="faint">Effective</span> <span class="mono">{summary.get()}</span></p>
          {props.effective.overrides?.length ? (
            <p class="eff-meta">Overrides: <span class="mono">{props.effective.overrides.join(', ')}</span></p>
          ) : null}
          {props.effective.notes?.length ? (
            <ul class="eff-notes">
              <For each={props.effective.notes} key={(n) => n}>{(n) => <li>{n()}</li>}</For>
            </ul>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

export default function PresetProfile(props: {
  preset: Signal<InferencePreset>;
  setPreset: (p: InferencePreset) => void;
  effective: EffectiveInference | null | undefined;
  profiler: PresetProfilerController;
  disabled?: boolean;
}) {
  const open = signal(false);
  const avail = computed(() => props.profiler.availability.get());
  const presetVal = {
    get: () => (avail.get().presets ? props.preset.get() : ('fast' as InferencePreset)),
    set: (v: InferencePreset) => props.setPreset(v),
  };
  const presetOptions = computed(() => {
    const a = avail.get();
    return INFERENCE_PRESET_OPTIONS.map((o) => ({
      value: o.value, label: o.label,
      disabled: !a.presets && o.value !== 'fast',
      tip: !a.presets && o.value !== 'fast' ? (a.presetsNote ?? undefined) : o.tip,
    }));
  });
  const rep = computed(() => avail.get().profile ? props.profiler.report.get() : null);
  const overBudget = computed(() => rep.get()?.meets_budget === false);
  const hint = computed(() => {
    const e = props.effective;
    return e?.preset && e.head !== 'o2o' && e.iou < 1 && Math.abs(e.iou - props.profiler.sliderIou()) > 0.001
      ? `Preset uses IoU ${e.iou.toFixed(2)} · drag slider to override` : null;
  });
  const isOverridden = computed(() => {
    const r = rep.get();
    return !!r && props.preset.get() !== r.recommended;
  });
  const showResetIou = computed(() =>
    props.profiler.iouOverride() !== null && (props.profiler.compare.get() !== null || props.effective?.head !== 'o2o'),
  );

  return (
    <div class="preset-wrap" data-preset-controls>
      <div class="preset-row">
        <span class="preset-label">Preset</span>
        <Segmented label="Inference preset" size="sm" bind:value={presetVal} options={presetOptions.get()} />
        {avail.get().presetsNote ? <p class="preset-note warn">{avail.get().presetsNote}</p> : null}
      </div>

      <EffectiveSummary effective={props.effective} />
      {showResetIou.get() ? (
        <Button size="sm" variant="ghost" onclick={props.profiler.resetIou}>Reset to preset</Button>
      ) : hint.get() ? <p class="preset-note">{hint.get()}</p> : null}

      <div class="prof-box" data-preset-profiler>
        <button type="button" class="prof-toggle" aria-expanded={open.get()} onclick={() => open.set(!open.peek())}>
          <ChevronRight size={14} class={open.get() ? 'chev open' : 'chev'} aria-hidden="true" />
          <span class="prof-title">{props.profiler.compare.get() ? 'Auto-profile Model A' : 'Auto-profile latency budget'}</span>
          {rep.get() ? <span class="prof-pill num" class:warn={overBudget.get()}>{inferencePresetLabel(rep.get()!.recommended)}</span> : null}
        </button>

        {open.get() ? (
          <div class="prof-body">
            <div class="prof-input-row">
              <label class="prof-field">
                <span class="preset-label">Budget (ms)</span>
                <input
                  type="text"
                  inputmode="decimal"
                  aria-label="Latency budget (ms)"
                  placeholder="Optional (e.g. 33.3)"
                  value={props.profiler.budgetText.get()}
                  oninput={(e) => props.profiler.budgetText.set(e.currentTarget.value)}
                />
              </label>
              {props.profiler.running.get() ? (
                <Button size="sm" variant="secondary" onclick={props.profiler.cancel}>Cancel</Button>
              ) : (
                <Button size="sm" variant="primary" disabled={!!props.disabled || !avail.get().profile || props.profiler.cancelling.get()} onclick={() => void props.profiler.run()}>
                  {props.profiler.cancelling.get() ? 'Cancelling…' : 'Profile device'}
                </Button>
              )}
            </div>

            <div class="prof-chips" role="group" aria-label="Quick latency budgets">
              {BUDGET_QUICK.map((q) => (
                <button
                  type="button"
                  class="prof-chip num"
                  class:on={props.profiler.budgetText.get().trim() === q.value}
                  title={q.tip}
                  onclick={() => props.profiler.budgetText.set(q.value)}
                >
                  {q.label}
                </button>
              ))}
              <button
                type="button"
                class="prof-chip"
                class:on={props.profiler.budgetText.get().trim() === ''}
                onclick={() => props.profiler.budgetText.set('')}
              >
                No cap
              </button>
            </div>

            {avail.get().profileNote ? <p class="preset-note warn">{avail.get().profileNote}</p> : null}
            {props.profiler.error.get() ? <p class="preset-note err" role="alert">{props.profiler.error.get()}</p> : null}

            {rep.get() ? (
              <div class="prof-results" data-profile-report>
                <p class="prof-meta num">
                  {rep.get()!.device} · {rep.get()!.precision} · {rep.get()!.probe_size.width}×{rep.get()!.probe_size.height} ({rep.get()!.probe_source}) · {rep.get()!.warmup}w/{rep.get()!.repeats}r
                </p>
                <div class="prof-table" role="list" aria-label="Measured presets">
                  <For each={rep.get()!.presets} key={(e) => e.preset}>
                    {(entry) => {
                      const isRec = () => rep.get()?.recommended === entry().preset;
                      const isActive = () => props.preset.get() === entry().preset;
                      return (
                        <button
                          type="button"
                          role="listitem"
                          class="prof-row"
                          class:active={isActive()}
                          class:rec={isRec() && !overBudget.get()}
                          data-profile-preset={entry().preset}
                          title={`Pre ${ms(entry().preprocess_ms)} · Infer ${ms(entry().inference_ms)} · Post ${ms(entry().postprocess_ms)}`}
                          onclick={() => props.profiler.selectPreset(entry().preset)}
                        >
                          <span class="prof-name">
                            {inferencePresetLabel(entry().preset)}
                            {isRec() ? (overBudget.get() ? <span class="prof-tag warn">Fastest (over)</span> : <span class="prof-tag rec">Rec</span>) : null}
                            {isActive() && !isRec() ? <span class="prof-tag ov">Override</span> : null}
                          </span>
                          <span class="prof-med num">{ms(entry().median_ms)}</span>
                          <span class="prof-p90 num">p90 {ms(entry().p90_ms)}</span>
                          {entry().meets_budget !== null && entry().meets_budget !== undefined ? (
                            <span class="prof-bud" class:ok={!!entry().meets_budget} class:over={!entry().meets_budget}>
                              {entry().meets_budget ? 'OK' : 'Over'}
                            </span>
                          ) : null}
                        </button>
                      );
                    }}
                  </For>
                </div>
                <p class="prof-reason" class:warn={overBudget.get()}>{rep.get()!.reason}</p>
                <div class="prof-actions">
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={!isOverridden.get()}
                    onclick={props.profiler.applyRecommended}
                  >
                    {isOverridden.get() ? `Apply ${inferencePresetLabel(rep.get()!.recommended)}` : `Using ${inferencePresetLabel(rep.get()!.recommended)}`}
                  </Button>
                </div>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

css`
  .preset-wrap { display: grid; gap: var(--space-2); min-width: 0; }
  .preset-row { display: grid; gap: var(--space-1); min-width: 0; }
  .preset-label { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .preset-note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .preset-note.warn { color: var(--warning-text); }
  .preset-note.err { color: var(--danger-text); }
  .eff-box { display: grid; gap: 2px; padding: var(--space-2); border-radius: var(--radius-sm); background: var(--bg-inset); font-size: var(--type-sm-size); }
  .eff-line { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); flex-wrap: wrap; }
  .eff-meta { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .eff-notes { display: grid; gap: 2px; margin-top: 2px; padding-left: var(--space-4); list-style: disc; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .prof-box { display: grid; gap: var(--space-2); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .prof-toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: 28px; padding: 0; color: var(--text-secondary); text-align: left; font-size: var(--type-sm-size); }
  .prof-toggle:hover { color: var(--text-primary); }
  .prof-toggle :global(svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .prof-toggle :global(svg.chev.open) { transform: rotate(90deg); }
  .prof-title { font-weight: var(--weight-medium); }
  .prof-pill { margin-left: auto; padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .prof-body { display: grid; gap: var(--space-2); }
  .prof-input-row { display: flex; align-items: flex-end; gap: var(--space-2); }
  .prof-field { flex: 1; display: grid; gap: 2px; min-width: 0; }
  .prof-field input { height: var(--control-sm); padding: 0 var(--space-2); border: 1px solid var(--line-control); border-radius: var(--radius-sm); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); min-width: 0; }
  .prof-chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .prof-chip { height: 24px; padding: 0 var(--space-2); border: 1px solid var(--line-subtle); border-radius: var(--radius-sm); background: transparent; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .prof-chip:hover { color: var(--text-primary); border-color: var(--line-strong); }
  .prof-chip.on { border-color: var(--accent-text); background: var(--accent-muted); color: var(--accent-text); }
  .prof-results { display: grid; gap: var(--space-2); padding: var(--space-2); border: 1px solid var(--line-subtle); border-radius: var(--radius-md); background: var(--bg-inset); }
  .prof-meta { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .prof-table { display: grid; gap: 4px; }
  .prof-row { display: grid; grid-template-columns: 1fr auto auto auto; align-items: center; gap: var(--space-2); padding: var(--space-1) var(--space-2); border: 1px solid transparent; border-radius: var(--radius-sm); background: var(--bg-panel); color: var(--text-primary); font-size: var(--type-sm-size); text-align: left; }
  .prof-row:hover { border-color: var(--line-strong); }
  .prof-row.active { border-color: var(--accent-text); background: var(--accent-muted); }
  .prof-name { display: inline-flex; align-items: center; gap: 4px; font-weight: var(--weight-medium); }
  .prof-tag { padding: 0 var(--space-1); border-radius: var(--radius-xs); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .prof-tag.rec { background: var(--success-muted); color: var(--success-text); }
  .prof-reason.warn { color: var(--warning-text); }
  .prof-name { flex-wrap: wrap; }
  .prof-pill.warn, .prof-tag.warn, .prof-tag.ov { background: var(--warning-muted); color: var(--warning-text); }
  .prof-med { font-weight: var(--weight-medium); }
  .prof-p90 { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .prof-bud { font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .prof-bud.ok { color: var(--success-text); }
  .prof-bud.over { color: var(--warning-text); }
  .prof-reason { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .prof-actions { display: flex; justify-content: flex-end; }
  @media (pointer: coarse) { .prof-field input { font-size: var(--type-lg-size); min-height: 44px; } }
`;
