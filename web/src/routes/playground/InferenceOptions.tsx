// Collapsible Inference Options controller & UI for Playground (Standard, SAHI, TTA, browser precision).
import ChevronRight from '$icons/chevron-right';
import { computed, createUniqueId, css, signal, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { InferencePreset, Prediction } from '$lib/api/types';
import {
  BROWSER_PRECISION_OPTIONS, DEFAULT_INFERENCE_CONFIG, DEFAULT_INFERENCE_PRESET, DEFAULT_TILE_OPTIONS, DEFAULT_TTA_OPTIONS,
  inferenceConfigKey, inferenceMetaOf, inferencePresetLabel, inferenceShortTag, normalizeBrowserPrecision, normalizeInferencePreset,
  scalesForPreset, TILE_OVERLAP_OPTIONS, TILE_SIZE_OPTIONS, ttaScalePreset,
  type BrowserEngine, type BrowserPrecision, type DetectorInfo, type InferenceConfig, type InferenceMode, type TtaScalePreset,
} from '$lib/inference/browser';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';
import type { RunOn } from './predict';
import PresetProfile, { type PresetProfilerController } from './PresetProfile';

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
      {props.profiler ? (
        <PresetProfile
          preset={props.ctrl.preset}
          setPreset={props.profiler.selectPreset}
          effective={props.effective}
          profiler={props.profiler}
          disabled={props.profileDisabled}
        />
      ) : null}
      <button type="button" class="inf-toggle" aria-expanded={open.get()} onclick={() => open.set(!open.peek())}>
        <ChevronRight size={14} class={open.get() ? 'chev open' : 'chev'} aria-hidden="true" />
        <span class="inf-title">Inference options</span>
        <span class="inf-badge num" class:active={!!activeBadge.get()}>{activeBadge.get() ?? 'Standard'}</span>
      </button>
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
  .inf-toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  .inf-toggle :global(svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .inf-toggle :global(svg.chev.open) { transform: rotate(90deg); }
  .inf-title { font-size: var(--type-base-size); line-height: var(--type-base-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .inf-badge { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); text-align: right; white-space: normal; }
  .inf-badge.active { padding: 0 var(--space-2); border-radius: var(--radius-sm); background: var(--accent-muted); color: var(--accent-text); font-weight: var(--weight-medium); }
  .inf-body, .inf-group { display: grid; gap: var(--space-3); }
  .inf-body { padding-top: var(--space-1); }
  .inf-row { display: grid; gap: var(--space-1); min-width: 0; }
  .inf-label { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .inf-note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .inf-note.warn { color: var(--warning-text); }
`;
