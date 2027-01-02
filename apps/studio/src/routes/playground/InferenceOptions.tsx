// Collapsible Inference Options (Standard, SAHI, TTA, browser precision) and Preset Profiler for Playground.
import { computed, createUniqueId, css, effect, For, onCleanup, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { EffectiveInference, InferencePreset, InferenceProfileReport, Prediction, PresetProfileEntry } from '$lib/api/types';
import { ms } from '$lib/format';
import {
  BROWSER_PRECISION_OPTIONS, DEFAULT_INFERENCE_CONFIG, DEFAULT_INFERENCE_PRESET, DEFAULT_TILE_OPTIONS, DEFAULT_TTA_OPTIONS,
  effectiveSummary, INFERENCE_PRESET_OPTIONS, inferenceConfigKey, inferenceMetaOf, inferencePresetLabel, inferenceShortTag,
  normalizeBrowserPrecision, normalizeInferencePreset, scalesForPreset, TILE_OVERLAP_OPTIONS, TILE_SIZE_OPTIONS, ttaScalePreset,
  type BrowserEngine, type BrowserPrecision, type DetectorInfo, type InferenceConfig, type InferenceMode, type TtaScalePreset,
} from '$lib/inference/browser';
import { selectProfilePreset } from '$lib/inference/options';
import Button from '$lib/ui/Button';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';
import { errorDetail } from '$lib/ui/toast';
import { browserWeightsFormat, imageBlob, sourceImageKey, type RunOn, type Source } from './predict';
import { DisclosureToggle } from './Rail';

export interface PresetProfilerInput {
  modelId: () => string | null; source: () => Source | null; runOn: () => RunOn; compareRunOn?: () => RunOn | null;
  localWeights: () => Map<string, File>; precision: () => BrowserPrecision; iouOverride: () => number | null;
  sliderIou: () => number; enhanced: () => boolean; streaming?: () => boolean; resetIou: () => void;
  setPreset: (p: InferencePreset) => void; engine: BrowserEngine; serverPresets: () => boolean;
  serverProfile: () => boolean; browserOff: () => string | null;
}
export interface PresetAvailability { presets: boolean; profile: boolean; presetsNote: string | null; profileNote: string | null }

export function resolvePresetAvailability(opts: { runOn: RunOn; isMock: boolean; serverPresets: boolean; serverProfile: boolean; browserOff: boolean; wasmProfile: boolean | null }): PresetAvailability {
  if (opts.runOn === 'server' || opts.isMock) {
    const { serverPresets: presets, serverProfile: profile } = opts;
    return {
      presets, profile,
      presetsNote: presets ? null : opts.browserOff ? 'This server does not advertise inference presets (inference_presets); running legacy plain NMS.' : 'This server does not advertise inference presets. Switch Run on to WebGPU or CPU, or upgrade folo serve.',
      profileNote: profile ? null : opts.browserOff ? 'This server does not support preset profiling (inference_profile).' : 'This server does not support preset profiling. Switch Run on to WebGPU or CPU, or upgrade folo serve.',
    };
  }
  if (opts.browserOff) return { presets: false, profile: false, presetsNote: 'In-browser runtime is not available.', profileNote: 'In-browser runtime is not available.' };
  const profile = opts.wasmProfile !== false;
  return { presets: profile, profile, presetsNote: profile ? null : 'This browser WASM build lacks presets. Running legacy plain NMS.', profileNote: profile ? null : 'This browser WASM build lacks FoloDetector.profile. Rebuild folo-wasm to enable profiling.' };
}

export function parseBudgetMs(raw: string): { value: number | undefined; error: string | null } {
  const trimmed = raw.trim();
  if (!trimmed) return { value: undefined, error: null };
  const n = Number(trimmed);
  return Number.isFinite(n) && n > 0 ? { value: n, error: null } : { value: undefined, error: 'Latency budget must be a positive number in milliseconds.' };
}

function simulateBrowserProfile(report: InferenceProfileReport, backend: 'webgpu' | 'cpu'): InferenceProfileReport {
  const mult = backend === 'webgpu' ? 1.45 : 8.5, sc = (n: number) => Number((n * mult).toFixed(2));
  const presets: PresetProfileEntry[] = report.presets.map((e) => {
    const median_ms = sc(e.median_ms);
    return { ...e, median_ms, p90_ms: sc(e.p90_ms), p95_ms: sc(e.p95_ms), min_ms: sc(e.min_ms), max_ms: sc(e.max_ms), preprocess_ms: sc(e.preprocess_ms), inference_ms: sc(e.inference_ms), postprocess_ms: sc(e.postprocess_ms), meets_budget: report.budget_ms != null ? median_ms <= report.budget_ms : null };
  });
  const { recommended, meets_budget, reason } = selectProfilePreset(presets, report.budget_ms ?? null, {
    recommended: report.recommended, meets_budget: report.meets_budget ?? null,
    reason: `Balanced is the checkpoint-aware default (${presets.map((e) => `${e.preset} ${e.median_ms.toFixed(2)} ms`).join(', ')}). Set a budget to select by latency.`,
  });
  return { ...report, backend, device: backend === 'webgpu' ? 'gpu:0' : 'cpu', presets, recommended, selected: report.overridden ? report.selected : recommended, meets_budget, reason };
}

export function usePresetProfiler(input: PresetProfilerInput) {
  const budget = signal('33.3'), running = signal(false), report = signal<InferenceProfileReport | null>(null), error = signal<string | null>(null);
  let activeCtrl: AbortController | null = null, seq = 0;
  const cancel = () => { seq++; activeCtrl?.abort(); activeCtrl = null; running.set(false); };
  onCleanup(cancel);
  const budgetText = { get: () => budget.get(), set: (text: string) => { if (budget.peek() !== text) { cancel(); report.set(null); error.set(null); budget.set(text); } } };
  const compare = computed(() => input.compareRunOn?.() ?? null);
  const availability = computed<PresetAvailability>(() => {
    const target = (runOn: RunOn) => resolvePresetAvailability({ runOn, isMock: hub.api.mock, serverPresets: input.serverPresets(), serverProfile: input.serverProfile(), browserOff: !!input.browserOff(), wasmProfile: input.engine.capabilities.profile });
    const a = target(input.runOn()), onB = compare.get();
    if (onB && a.presets !== target(onB).presets) { a.presetsNote = `Model ${a.presets ? 'B' : 'A'} uses legacy plain NMS. Presets apply only to Model ${a.presets ? 'A' : 'B'}.`; a.presets = true; }
    if (input.enhanced()) { a.profile = false; a.profileNote = 'Auto-profile measures a single pass. Switch Inference to Standard to profile.'; }
    else if (input.streaming?.()) { a.profile = false; a.profileNote = 'Pause live capture before profiling so incoming frames do not interrupt the measurement.'; }
    return a;
  });
  const cancelling = computed(() => !running.get() && input.runOn() !== 'server' && !hub.api.mock && input.engine.profiling);
  const scope = () => { const id = input.modelId(), src = input.source(); return [id, input.runOn(), input.precision(), input.enhanced(), !!input.streaming?.(), hub.epoch, id && input.localWeights().get(id), src && sourceImageKey(src)]; };
  let lastScope = scope();
  const changed = (a: ReturnType<typeof scope>, b: ReturnType<typeof scope>) => a.some((v, i) => v !== b[i]);
  effect(() => { const next = scope(); if (changed(next, lastScope)) untrack(() => { cancel(); report.set(null); error.set(null); }); lastScope = next; });

  async function run(): Promise<InferenceProfileReport | null> {
    const id = input.modelId();
    if (!id || running.peek() || cancelling.peek() || !availability.peek().profile) return null;
    report.set(null);
    const parsed = parseBudgetMs(budget.peek());
    if (parsed.error) { error.set(parsed.error); return null; }
    cancel();
    const mySeq = ++seq, started = scope(), ctrl = (activeCtrl = new AbortController());
    running.set(true); error.set(null);
    const on = input.runOn(), src = input.source();
    try {
      let res: InferenceProfileReport;
      if (on === 'server' || hub.api.mock) {
        if (typeof hub.api.profileModel !== 'function') throw new Error('This API client does not support preset profiling.');
        const base = await hub.api.profileModel(id, { ...(parsed.value !== undefined ? { budget_ms: parsed.value } : {}), ...(src?.kind === 'dataset' ? { dataset_id: src.ds.id, image_id: src.img.id } : {}) }, ctrl.signal);
        res = hub.api.mock && on !== 'server' ? simulateBrowserProfile(base, on) : base;
      } else {
        const file = input.localWeights().get(id) ?? null, effPrec = normalizeBrowserPrecision(input.precision());
        const weightsFormat = browserWeightsFormat(on, effPrec), stored = weightsFormat === 'stored' ? 'stored' : undefined;
        const tag = file ? null : await (stored ? hub.api.modelWeightsTag(id, ctrl.signal, stored) : hub.api.modelWeightsTag(id, ctrl.signal));
        if (ctrl.signal.aborted) return null;
        res = await input.engine.profile({ modelId: id, file, download: () => (stored ? hub.api.modelWeights(id, undefined, stored) : hub.api.modelWeights(id)), tag, weightsFormat, backend: on, precision: effPrec, ...(src ? { image: () => imageBlob(src, ctrl.signal), imageKey: sourceImageKey(src) } : {}), options: parsed.value !== undefined ? { budgetMs: parsed.value } : undefined, signal: ctrl.signal });
      }
      if (ctrl.signal.aborted || mySeq !== seq || changed(scope(), started)) return null;
      report.set(res); return res;
    } catch (e: unknown) {
      if (ctrl.signal.aborted || mySeq !== seq || changed(scope(), started)) return null;
      error.set(errorDetail(e)); return null;
    } finally { if (mySeq === seq) { activeCtrl = null; running.set(false); } }
  }

  return {
    budgetText, running, cancelling, report, error, availability, compare, run, cancel,
    iouOverride: input.iouOverride, sliderIou: input.sliderIou, resetIou: input.resetIou,
    applyRecommended: () => { const r = report.peek(); if (r && availability.peek().profile) input.setPreset(r.recommended); },
    selectPreset: (p: InferencePreset) => input.setPreset(p),
  };
}
export type PresetProfilerController = ReturnType<typeof usePresetProfiler>;

const BUDGET_QUICK = [{ label: '16.7 ms', value: '16.7', tip: '60 fps budget' }, { label: '33.3 ms', value: '33.3', tip: '30 fps budget' }, { label: '100 ms', value: '100', tip: '10 fps budget' }] as const;

export function EffectiveSummary(props: { effective: EffectiveInference | null | undefined }) {
  const summary = computed(() => effectiveSummary(props.effective));
  return <>{props.effective && summary.get() ? <div class="eff-box" data-effective-inference><p class="eff-line"><span class="faint">Effective</span> <span class="mono">{summary.get()}</span></p>{props.effective.overrides?.length ? <p class="eff-meta">Overrides: <span class="mono">{props.effective.overrides.join(', ')}</span></p> : null}{props.effective.notes?.length ? <ul class="eff-notes"><For each={props.effective.notes} key={(n) => n}>{(n) => <li>{n()}</li>}</For></ul> : null}</div> : null}</>;
}

export function PresetProfile(props: { preset: Signal<InferencePreset>; setPreset: (p: InferencePreset) => void; effective: EffectiveInference | null | undefined; profiler: PresetProfilerController; disabled?: boolean }) {
  const open = signal(false), avail = computed(() => props.profiler.availability.get());
  const presetVal = { get: () => (avail.get().presets ? props.preset.get() : ('fast' as InferencePreset)), set: (v: InferencePreset) => props.setPreset(v) };
  const presetOptions = computed(() => { const a = avail.get(); return INFERENCE_PRESET_OPTIONS.map((o) => ({ value: o.value, label: o.label, disabled: !a.presets && o.value !== 'fast', tip: !a.presets && o.value !== 'fast' ? (a.presetsNote ?? undefined) : o.tip })); });
  const rep = computed(() => (avail.get().profile ? props.profiler.report.get() : null)), overBudget = computed(() => rep.get()?.meets_budget === false);
  const hint = computed(() => { const e = props.effective; return e?.preset && e.head !== 'o2o' && e.iou < 1 && Math.abs(e.iou - props.profiler.sliderIou()) > 0.001 ? `Preset uses IoU ${e.iou.toFixed(2)} · drag slider to override` : null; });
  const isOverridden = computed(() => { const r = rep.get(); return !!r && props.preset.get() !== r.recommended; });
  const showResetIou = computed(() => props.profiler.iouOverride() !== null && (props.profiler.compare.get() !== null || props.effective?.head !== 'o2o'));
  return (
    <div class="preset-wrap" data-preset-controls>
      <div class="preset-row"><span class="preset-label">Preset</span><Segmented label="Inference preset" size="sm" bind:value={presetVal} options={presetOptions.get()} />{avail.get().presetsNote ? <p class="preset-note warn">{avail.get().presetsNote}</p> : null}</div>
      <EffectiveSummary effective={props.effective} />
      {showResetIou.get() ? <Button size="sm" variant="ghost" onclick={props.profiler.resetIou}>Reset to preset</Button> : hint.get() ? <p class="preset-note">{hint.get()}</p> : null}
      <div class="prof-box" data-preset-profiler>
        <DisclosureToggle open={open.get()} toggleClass="prof-toggle" titleClass="prof-title" title={props.profiler.compare.get() ? 'Auto-profile Model A' : 'Auto-profile latency budget'} onToggle={() => open.set(!open.peek())} badge={() => <>{rep.get() ? <span class="prof-pill num" class:warn={overBudget.get()}>{inferencePresetLabel(rep.get()!.recommended)}</span> : null}</>} />
        {open.get() ? (
          <div class="prof-body">
            <div class="prof-input-row">
              <label class="prof-field"><span class="preset-label">Budget (ms)</span><input type="text" inputmode="decimal" aria-label="Latency budget (ms)" placeholder="Optional (e.g. 33.3)" value={props.profiler.budgetText.get()} oninput={(e) => props.profiler.budgetText.set(e.currentTarget.value)} /></label>
              {props.profiler.running.get() ? <Button size="sm" variant="secondary" onclick={props.profiler.cancel}>Cancel</Button>
                : <Button size="sm" variant="primary" disabled={!!props.disabled || !avail.get().profile || props.profiler.cancelling.get()} onclick={() => void props.profiler.run()}>{props.profiler.cancelling.get() ? 'Cancelling…' : 'Profile device'}</Button>}
            </div>
            <div class="prof-chips" role="group" aria-label="Quick latency budgets">
              {BUDGET_QUICK.map((q) => <button type="button" class="prof-chip num" class:on={props.profiler.budgetText.get().trim() === q.value} title={q.tip} onclick={() => props.profiler.budgetText.set(q.value)}>{q.label}</button>)}
              <button type="button" class="prof-chip" class:on={props.profiler.budgetText.get().trim() === ''} onclick={() => props.profiler.budgetText.set('')}>No cap</button>
            </div>
            {avail.get().profileNote ? <p class="preset-note warn">{avail.get().profileNote}</p> : null}
            {props.profiler.error.get() ? <p class="preset-note err" role="alert">{props.profiler.error.get()}</p> : null}
            {rep.get() ? (
              <div class="prof-results" data-profile-report>
                <p class="prof-meta num">{rep.get()!.device} · {rep.get()!.precision} · {rep.get()!.probe_size.width}×{rep.get()!.probe_size.height} ({rep.get()!.probe_source}) · {rep.get()!.warmup}w/{rep.get()!.repeats}r</p>
                <div class="prof-table" role="list" aria-label="Measured presets">
                  <For each={rep.get()!.presets} key={(e) => e.preset}>{(entry) => {
                    const isRec = () => rep.get()?.recommended === entry().preset, isActive = () => props.preset.get() === entry().preset;
                    return (
                      <button type="button" role="listitem" class="prof-row" class:active={isActive()} class:rec={isRec() && !overBudget.get()} data-profile-preset={entry().preset} title={`Pre ${ms(entry().preprocess_ms)} · Infer ${ms(entry().inference_ms)} · Post ${ms(entry().postprocess_ms)}`} onclick={() => props.profiler.selectPreset(entry().preset)}>
                        <span class="prof-name">{inferencePresetLabel(entry().preset)}{isRec() ? (overBudget.get() ? <span class="prof-tag warn">Fastest (over)</span> : <span class="prof-tag rec">Rec</span>) : null}{isActive() && !isRec() ? <span class="prof-tag ov">Override</span> : null}</span>
                        <span class="prof-med num">{ms(entry().median_ms)}</span><span class="prof-p90 num">p90 {ms(entry().p90_ms)}</span>
                        {entry().meets_budget != null ? <span class="prof-bud" class:ok={!!entry().meets_budget} class:over={!entry().meets_budget}>{entry().meets_budget ? 'OK' : 'Over'}</span> : null}
                      </button>
                    );
                  }}</For>
                </div>
                <p class="prof-reason" class:warn={overBudget.get()}>{rep.get()!.reason}</p>
                <div class="prof-actions"><Button size="sm" variant="secondary" disabled={!isOverridden.get()} onclick={props.profiler.applyRecommended}>{isOverridden.get() ? `Apply ${inferencePresetLabel(rep.get()!.recommended)}` : `Using ${inferencePresetLabel(rep.get()!.recommended)}`}</Button></div>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

interface InferenceAvailability { sahi: boolean; tta: boolean; sahiReason: string | null; ttaReason: string | null; note: string | null }
interface UseInferenceOptionsInput {
  runOn: Signal<RunOn>; compareRunOn?: () => RunOn | null; activePredictions?: () => (Prediction | null)[];
  engine: BrowserEngine; browserOff: () => string | null; serverPredictOptions: () => boolean; serverPresets?: () => boolean;
}

const unavailable = (reason: string): InferenceAvailability => ({ sahi: false, tta: false, sahiReason: reason, ttaReason: reason, note: reason });

export function resolveInferenceAvailability(opts: {
  runOn: RunOn; isMock: boolean; browserOff: boolean; serverPredictOptions: boolean; wasmTiled: boolean | null; wasmTta: boolean | null;
}): InferenceAvailability {
  if (opts.isMock) return unavailable('Demo mode simulates single-pass detections. Connect to a live server for SAHI and TTA.');
  if (opts.runOn === 'server') {
    if (opts.serverPredictOptions) return { sahi: true, tta: true, sahiReason: null, ttaReason: null, note: null };
    return unavailable(opts.browserOff ? 'This server does not advertise SAHI or TTA support (predict_options).' : 'This server does not support SAHI or TTA. Switch Run on to WebGPU or CPU, or upgrade folo serve.');
  }
  const sahi = opts.wasmTiled !== false, tta = opts.wasmTta !== false;
  const sahiReason = sahi ? null : 'This browser WASM build lacks detectTiled. Rebuild folo-wasm to enable SAHI.';
  const ttaReason = tta ? null : 'This browser WASM build lacks detectTta. Rebuild folo-wasm to enable TTA.';
  return { sahi, tta, sahiReason, ttaReason, note: !sahi && !tta ? 'This browser WASM build lacks SAHI and TTA (detectTiled / detectTta). Rebuild folo-wasm to enable them.' : (sahiReason ?? ttaReason) };
}

export function useInferenceOptions(input: UseInferenceOptionsInput) {
  const preset = signal<InferencePreset>(DEFAULT_INFERENCE_PRESET);
  const mode = signal<InferenceMode>('standard'), tileSize = signal<number>(DEFAULT_TILE_OPTIONS.tileSize);
  const overlap = signal<number>(DEFAULT_TILE_OPTIONS.overlap), fullImage = signal<boolean>(DEFAULT_TILE_OPTIONS.fullImage);
  const hflip = signal<boolean>(DEFAULT_TTA_OPTIONS.hflip), scalePreset = signal<TtaScalePreset>(ttaScalePreset(DEFAULT_TTA_OPTIONS.scales));
  const precision = signal<BrowserPrecision>('auto');

  const modeConfig = computed<InferenceConfig>(() => ({
    preset: preset.get(), mode: mode.get(), tile: { tileSize: tileSize.get(), overlap: overlap.get(), fullImage: fullImage.get() },
    tta: { hflip: hflip.get(), scales: scalesForPreset(scalePreset.get()) },
  }));
  const config = computed<InferenceConfig>(() => { const p = precision.get(), base = modeConfig.get(); return p !== 'auto' ? { ...base, precision: p } : base; });
  const activeBrowserBackends = computed(() => {
    const set = new Set<string>();
    if (input.browserOff()) return set;
    if (input.runOn.get() !== 'server') set.add(input.runOn.get());
    const onB = input.compareRunOn?.() ?? null;
    if (onB && onB !== 'server') set.add(onB);
    return set;
  });
  const hasBrowserBackend = computed(() => activeBrowserBackends.get().size > 0);
  const hasWebGpuBackend = computed(() => activeBrowserBackends.get().has('webgpu'));
  const engineInfo = computed<DetectorInfo | null>(() => input.engine.info);
  const activePrecisionFallback = computed<string | null>(() => {
    const backends = activeBrowserBackends.get();
    if (!backends.size) return null;
    const wantPrec = precision.get();
    for (const p of input.activePredictions?.() ?? []) {
      if (!p?.backend || !backends.has(p.backend)) continue;
      const info = input.engine.infoFor(p), reqPrec = input.engine.precisionFor(p);
      if (info?.precisionFallback && (reqPrec === null || reqPrec === wantPrec)) return info.precisionFallback;
    }
    return null;
  });

  const precisionFor = (on: RunOn): BrowserPrecision => (on === 'server' ? 'auto' : precision.get());
  const availabilityFor = (on: RunOn): InferenceAvailability => resolveInferenceAvailability({
    runOn: on, isMock: hub.api.mock || hub.serverMock === true, browserOff: !!input.browserOff(),
    serverPredictOptions: input.serverPredictOptions(), wasmTiled: input.engine.capabilities.tiled, wasmTta: input.engine.capabilities.tta,
  });
  const availability = computed<InferenceAvailability>(() => {
    const a = availabilityFor(input.runOn.get()), onB = input.compareRunOn?.() ?? null;
    if (!onB || onB === input.runOn.get()) return a;
    const b = availabilityFor(onB), sahi = a.sahi || b.sahi, tta = a.tta || b.tta;
    const note = !sahi && !tta ? (a.note ?? b.note) : a.sahi !== b.sahi || a.tta !== b.tta ? `${!a.sahi || !a.tta ? 'Model A' : 'Model B'}'s backend does not support SAHI or TTA and will run Standard.` : null;
    return { sahi, tta, sahiReason: sahi ? null : (a.sahiReason ?? b.sahiReason), ttaReason: tta ? null : (a.ttaReason ?? b.ttaReason), note };
  });

  const effectiveFor = (on: RunOn): InferenceConfig => {
    const cfg = modeConfig.get();
    if (cfg.mode === 'standard') return cfg;
    const avail = availabilityFor(on);
    return (cfg.mode === 'sahi' && !avail.sahi) || (cfg.mode === 'tta' && !avail.tta) ? { ...DEFAULT_INFERENCE_CONFIG, preset: cfg.preset } : cfg;
  };
  const effective = computed(() => effectiveFor(input.runOn.get()));
  const effectiveKey = computed(() => inferenceConfigKey(effective.get()));
  const effectiveMeta = computed(() => inferenceMetaOf(effective.get()));
  const badge = computed(() => {
    const onB = input.compareRunOn?.() ?? null;
    const modeTag = inferenceShortTag(effectiveMeta.get() ?? (onB ? inferenceMetaOf(effectiveFor(onB)) : undefined));
    const prec = hasBrowserBackend.get() ? precision.get() : 'auto';
    const precTag = prec === 'int8' ? 'INT8' : prec !== 'auto' ? prec : null;
    const legacy = (on: RunOn) => on === 'server' || hub.api.mock
      ? input.serverPresets?.() === false : !!input.browserOff() || input.engine.capabilities.profile === false;
    const legacyA = legacy(input.runOn.get()), legacyB = onB ? legacy(onB) : legacyA;
    const shown = legacyA && legacyB ? 'fast' : preset.get();
    const presetTag = legacyA !== legacyB && shown !== 'fast'
      ? `${inferencePresetLabel(shown)} (${legacyA ? 'A' : 'B'}: Fast)`
      : shown !== DEFAULT_INFERENCE_PRESET ? inferencePresetLabel(shown) : null;
    const parts = [presetTag, modeTag, precTag].filter(Boolean);
    return parts.length ? parts.join(' · ') : null;
  });
  const displayMode = computed<InferenceMode>(() => {
    const m = modeConfig.get().mode;
    if (m === 'standard') return 'standard';
    const avail = availability.get();
    return (m === 'sahi' && !avail.sahi) || (m === 'tta' && !avail.tta) ? 'standard' : m;
  });

  function restore(saved: InferenceConfig) {
    preset.set(normalizeInferencePreset(saved.preset));
    mode.set(saved.mode); tileSize.set(saved.tile.tileSize); overlap.set(saved.tile.overlap); fullImage.set(saved.tile.fullImage);
    hflip.set(saved.tta.hflip); scalePreset.set(ttaScalePreset(saved.tta.scales)); precision.set(normalizeBrowserPrecision(saved.precision));
  }

  return {
    preset, mode, displayMode, tileSize, overlap, fullImage, hflip, scalePreset, precision,
    hasBrowserBackend, hasWebGpuBackend, engineInfo, activePrecisionFallback, precisionFor,
    config, availability, effective, effectiveKey, effectiveMeta, badge, availabilityFor, effectiveFor,
    setPreset: (next: InferencePreset) => preset.set(normalizeInferencePreset(next)),
    setMode: (next: InferenceMode) => { const a = availability.peek(); if ((next === 'sahi' && !a.sahi) || (next === 'tta' && !a.tta)) return; mode.set(next); },
    restore, reset: () => restore(DEFAULT_INFERENCE_CONFIG),
  };
}

type InferenceOptionsController = ReturnType<typeof useInferenceOptions>;

const TILE_SIZE_SEG = TILE_SIZE_OPTIONS.map((px) => ({ value: String(px), label: `${px}` }));
const OVERLAP_SEG = TILE_OVERLAP_OPTIONS.map((v) => ({ value: String(v), label: `${Math.round(v * 100)}%` }));
const TTA_SCALE_SEG: { value: TtaScalePreset; label: string }[] = [{ value: 'multi', label: '3 scales' }, { value: 'single', label: '1.0× only' }];

export default function InferenceOptions(props: {
  ctrl: InferenceOptionsController; inline?: boolean; profiler?: PresetProfilerController;
  effective?: Prediction['effective']; profileDisabled?: boolean;
}) {
  const open = signal(false), noteId = `inf-note-${createUniqueId()}`;
  const modeValue = { get: () => props.ctrl.displayMode.get(), set: (v: InferenceMode) => props.ctrl.setMode(v) };
  const tileSizeValue = { get: () => String(props.ctrl.tileSize.get()), set: (v: string) => props.ctrl.tileSize.set(Number(v)) };
  const overlapValue = { get: () => String(props.ctrl.overlap.get()), set: (v: string) => props.ctrl.overlap.set(Number(v)) };
  const scaleValue = { get: () => props.ctrl.scalePreset.get(), set: (v: TtaScalePreset) => props.ctrl.scalePreset.set(v) };

  const modeOptions = computed(() => {
    const a = props.ctrl.availability.get();
    return [{ value: 'standard' as const, label: 'Standard' }, { value: 'sahi' as const, label: 'SAHI', disabled: !a.sahi, tip: a.sahiReason ?? undefined }, { value: 'tta' as const, label: 'TTA', disabled: !a.tta, tip: a.ttaReason ?? undefined }];
  });
  const activeBadge = computed(() => props.ctrl.badge.get()), availNote = computed(() => props.ctrl.availability.get().note);
  const precisionFallback = computed(() => props.ctrl.activePrecisionFallback.get());
  const precisionNote = computed(() => {
    if (!props.ctrl.hasBrowserBackend.get()) return null;
    const fb = precisionFallback.get();
    if (fb) return fb;
    const p = props.ctrl.precision.get();
    if (p === 'int8') return props.ctrl.hasWebGpuBackend.get() ? 'INT8 runs on the CPU backend; WebGPU executes in f32.' : 'Runs quantized INT8 weights on CPU (requires folo.quant calibration in the .folo file).';
    return p === 'auto' ? 'Auto uses INT8 on CPU for quantized checkpoints (folo.quant), else f32.' : null;
  });

  return (
    <div class="inf-opt" class:inline={!!props.inline} data-inference-options>
      {props.profiler ? <PresetProfile preset={props.ctrl.preset} setPreset={props.profiler.selectPreset} effective={props.effective} profiler={props.profiler} disabled={props.profileDisabled} /> : null}
      <DisclosureToggle
        open={open.get()} toggleClass="inf-toggle" titleClass="inf-title" title="Inference options"
        onToggle={() => open.set(!open.peek())}
        badge={() => <span class="inf-badge num" class:active={!!activeBadge.get()}>{activeBadge.get() ?? 'Standard'}</span>}
      />
      {open.get() ? (
        <div class="inf-body">
          <div class="inf-row"><span class="inf-label">Mode</span><Segmented label="Inference mode" size="sm" describedby={availNote.get() ? noteId : undefined} bind:value={modeValue} options={modeOptions.get()} /></div>
          {props.ctrl.hasBrowserBackend.get() ? (
            <div class="inf-row" data-browser-precision-control>
              <span class="inf-label">Browser precision</span>
              <Segmented label="Browser precision" size="sm" bind:value={props.ctrl.precision} options={[...BROWSER_PRECISION_OPTIONS]} />
              {precisionNote.get() ? <p class="inf-note" class:warn={!!precisionFallback.get()} data-precision-fallback-hint={precisionFallback.get() ? '' : undefined}>{precisionNote.get()}</p> : null}
            </div>
          ) : null}
          {props.ctrl.displayMode.get() === 'sahi' ? (
            <div class="inf-group" role="group" aria-label="SAHI tiled inference options">
              <div class="inf-row"><span class="inf-label">Tile size (px)</span><Segmented label="Tile size" size="sm" bind:value={tileSizeValue} options={TILE_SIZE_SEG} /></div>
              <div class="inf-row"><span class="inf-label">Overlap</span><Segmented label="Tile overlap" size="sm" bind:value={overlapValue} options={OVERLAP_SEG} /></div>
              <Switch label="Full-image pass" hint="Run one whole-image pass alongside tiles so large objects stay intact." bind:checked={props.ctrl.fullImage} />
            </div>
          ) : props.ctrl.displayMode.get() === 'tta' ? (
            <div class="inf-group" role="group" aria-label="TTA options">
              <div class="inf-row"><span class="inf-label">Scales</span><Segmented label="TTA scales" size="sm" bind:value={scaleValue} options={TTA_SCALE_SEG} /></div>
              <Switch label="Horizontal flip" hint="Mirror each scale and fuse overlapping detections." bind:checked={props.ctrl.hflip} />
            </div>
          ) : null}
          {availNote.get() ? <p class="inf-note" id={noteId}>{availNote.get()}</p> : null}
        </div>
      ) : null}
    </div>
  );
}

css`
  .inf-opt { display: grid; gap: var(--space-2); min-width: 0; }
  .inf-opt.inline { margin-top: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .inf-opt :global(.inf-title) { font-size: var(--type-base-size); line-height: var(--type-base-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .inf-badge { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); text-align: right; white-space: normal; }
  .inf-badge.active { padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-weight: var(--weight-medium); }
  .inf-body, .inf-group { display: grid; gap: var(--space-3); }
  .inf-body { padding-top: var(--space-1); }
  .inf-row { display: grid; gap: var(--space-1); min-width: 0; }
  .inf-label { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .inf-note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .inf-note.warn { color: var(--warning-text); }
  .preset-wrap, .preset-row { display: grid; gap: var(--space-2); min-width: 0; }
  .preset-row { gap: var(--space-1); }
  .preset-label, .preset-note, .eff-box, .eff-meta, .eff-notes, .prof-box :global(.prof-toggle), .prof-pill, .prof-chip, .prof-meta, .prof-row, .prof-tag, .prof-p90, .prof-bud, .prof-reason { font-size: var(--type-sm-size); }
  .preset-label { color: var(--text-secondary); }
  .preset-note, .prof-reason { line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .preset-note.warn, .prof-reason.warn, .prof-bud.over { color: var(--warning-text); }
  .preset-note.err { color: var(--danger-text); }
  .eff-box { display: grid; gap: 2px; padding: var(--space-2); border-radius: var(--radius-sm); background: var(--bg-inset); }
  .eff-line { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); flex-wrap: wrap; }
  .eff-meta, .prof-meta, .prof-p90 { color: var(--text-tertiary); }
  .eff-notes { display: grid; gap: 2px; margin-top: 2px; padding-left: var(--space-4); list-style: disc; color: var(--text-tertiary); }
  .prof-box { display: grid; gap: var(--space-2); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .prof-box :global(.prof-toggle) { min-height: 28px; color: var(--text-secondary); }
  .prof-box :global(.prof-toggle:hover) { color: var(--text-primary); }
  .prof-box :global(.prof-title), .prof-pill, .prof-name, .prof-tag, .prof-med, .prof-bud { font-weight: var(--weight-medium); }
  .prof-pill { margin-left: auto; padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); }
  .prof-body, .prof-results { display: grid; gap: var(--space-2); }
  .prof-input-row { display: flex; align-items: flex-end; gap: var(--space-2); }
  .prof-field { flex: 1; display: grid; gap: 2px; min-width: 0; }
  .prof-field input { height: var(--control-sm); padding: 0 var(--space-2); border: 1px solid var(--line-control); border-radius: var(--radius-sm); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); min-width: 0; }
  .prof-chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .prof-chip { height: 24px; padding: 0 var(--space-2); border: 1px solid var(--line-subtle); border-radius: var(--radius-sm); background: transparent; color: var(--text-tertiary); }
  .prof-chip:hover { color: var(--text-primary); border-color: var(--line-strong); }
  .prof-chip.on { border-color: var(--accent-text); background: var(--accent-muted); color: var(--accent-text); }
  .prof-results { padding: var(--space-2); border: 1px solid var(--line-subtle); border-radius: var(--radius-md); background: var(--bg-inset); }
  .prof-table { display: grid; gap: 4px; }
  .prof-row { display: grid; grid-template-columns: 1fr auto auto auto; align-items: center; gap: var(--space-2); padding: var(--space-1) var(--space-2); border: 1px solid transparent; border-radius: var(--radius-sm); background: var(--bg-panel); color: var(--text-primary); text-align: left; }
  .prof-row:hover { border-color: var(--line-strong); }
  .prof-row.active { border-color: var(--accent-text); background: var(--accent-muted); }
  .prof-name { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 4px; }
  .prof-tag { padding: 0 var(--space-1); border-radius: var(--radius-xs); }
  .prof-tag.rec { background: var(--success-muted); color: var(--success-text); }
  .prof-pill.warn, .prof-tag.warn, .prof-tag.ov { background: var(--warning-muted); color: var(--warning-text); }
  .prof-bud.ok { color: var(--success-text); }
  .prof-reason { color: var(--text-secondary); }
  .prof-actions { display: flex; justify-content: flex-end; }
  @media (pointer: coarse) { .prof-field input { font-size: var(--type-lg-size); min-height: 44px; } }
`;
