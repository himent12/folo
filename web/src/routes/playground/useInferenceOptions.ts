// Reactive controller for Playground inference options (Standard, SAHI tiled, TTA, and browser WASM precision).
import { computed, signal, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Prediction } from '$lib/api/types';
import {
  DEFAULT_INFERENCE_CONFIG,
  DEFAULT_TILE_OPTIONS,
  DEFAULT_TTA_OPTIONS,
  inferenceConfigKey,
  inferenceMetaOf,
  inferenceShortTag,
  normalizeBrowserPrecision,
  scalesForPreset,
  ttaScalePreset,
  type BrowserEngine,
  type BrowserPrecision,
  type DetectorInfo,
  type InferenceConfig,
  type InferenceMode,
  type TtaScalePreset,
} from '$lib/inference/browser';
import type { RunOn } from './predict';

export interface InferenceAvailability { sahi: boolean; tta: boolean; sahiReason: string | null; ttaReason: string | null; note: string | null }
export interface UseInferenceOptionsInput {
  runOn: Signal<RunOn>;
  compareRunOn?: () => RunOn | null;
  activePredictions?: () => (Prediction | null)[];
  engine: BrowserEngine;
  browserOff: () => string | null;
  serverPredictOptions: () => boolean;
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
  return {
    sahi, tta, sahiReason, ttaReason,
    note: !sahi && !tta ? 'This browser WASM build lacks SAHI and TTA (detectTiled / detectTta). Rebuild folo-wasm to enable them.' : (sahiReason ?? ttaReason),
  };
}

export function useInferenceOptions(input: UseInferenceOptionsInput) {
  const mode = signal<InferenceMode>('standard');
  const tileSize = signal<number>(DEFAULT_TILE_OPTIONS.tileSize);
  const overlap = signal<number>(DEFAULT_TILE_OPTIONS.overlap);
  const fullImage = signal<boolean>(DEFAULT_TILE_OPTIONS.fullImage);
  const hflip = signal<boolean>(DEFAULT_TTA_OPTIONS.hflip);
  const scalePreset = signal<TtaScalePreset>(ttaScalePreset(DEFAULT_TTA_OPTIONS.scales));
  const precision = signal<BrowserPrecision>('auto');

  const modeConfig = computed<InferenceConfig>(() => ({
    mode: mode.get(),
    tile: { tileSize: tileSize.get(), overlap: overlap.get(), fullImage: fullImage.get() },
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
  const availabilityFor = (on: RunOn): InferenceAvailability =>
    resolveInferenceAvailability({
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
    return (cfg.mode === 'sahi' && !avail.sahi) || (cfg.mode === 'tta' && !avail.tta) ? DEFAULT_INFERENCE_CONFIG : cfg;
  };
  const effective = computed(() => effectiveFor(input.runOn.get()));
  const effectiveKey = computed(() => inferenceConfigKey(effective.get()));
  const effectiveMeta = computed(() => inferenceMetaOf(effective.get()));
  const badge = computed(() => {
    const onB = input.compareRunOn?.() ?? null;
    const modeTag = inferenceShortTag(effectiveMeta.get() ?? (onB ? inferenceMetaOf(effectiveFor(onB)) : undefined));
    const prec = hasBrowserBackend.get() ? precision.get() : 'auto';
    const precTag = prec === 'int8' ? 'INT8' : prec !== 'auto' ? prec : null;
    return modeTag && precTag ? `${modeTag} · ${precTag}` : (modeTag ?? precTag);
  });
  const displayMode = computed<InferenceMode>(() => {
    const m = modeConfig.get().mode;
    if (m === 'standard') return 'standard';
    const avail = availability.get();
    return (m === 'sahi' && !avail.sahi) || (m === 'tta' && !avail.tta) ? 'standard' : m;
  });

  function restore(saved: InferenceConfig) {
    mode.set(saved.mode);
    tileSize.set(saved.tile.tileSize);
    overlap.set(saved.tile.overlap);
    fullImage.set(saved.tile.fullImage);
    hflip.set(saved.tta.hflip);
    scalePreset.set(ttaScalePreset(saved.tta.scales));
    precision.set(normalizeBrowserPrecision(saved.precision));
  }

  return {
    mode, displayMode, tileSize, overlap, fullImage, hflip, scalePreset, precision,
    hasBrowserBackend, hasWebGpuBackend, engineInfo, activePrecisionFallback, precisionFor,
    config, availability, effective, effectiveKey, effectiveMeta, badge, availabilityFor, effectiveFor,
    setMode: (next: InferenceMode) => { const a = availability.peek(); if ((next === 'sahi' && !a.sahi) || (next === 'tta' && !a.tta)) return; mode.set(next); },
    restore, reset: () => restore(DEFAULT_INFERENCE_CONFIG),
  };
}

export type InferenceOptionsController = ReturnType<typeof useInferenceOptions>;
