/**
 * Visual A/B comparison viewport for the Playground image canvas: renders Model A and Model B side-by-side or in
 * an interactive split-overlay curtain view sharing one synchronized image-space `ZoomState`.
 */
import ArrowLeftRight from '$icons/arrow-left-right';
import FileUp from '$icons/file-up';
import { bindable, css, effect, onCleanup, onWindow, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { DatasetImage as Img, Model, Prediction } from '$lib/api/types';
import DetectionView from '$lib/detect/DetectionView';
import { ms } from '$lib/format';
import { PHASE_TEXT, type BrowserEngine } from '$lib/inference/browser';
import Button from '$lib/ui/Button';
import { errorDetail } from '$lib/ui/toast';
import type { CompareViewMode } from './compare';
import type { RunOn } from './predict';
import { sourceImageKey, type Source } from './source';
import type { Det } from './viewState';
import ZoomStage, { ZoomHud, type ZoomState } from './ZoomStage';

export interface CompareStageProps {
  source: Source;
  src: string | null;
  dims: { width: number; height: number };
  sourceName: string;
  onImageLoad?: (ok: boolean) => void;
  view: CompareViewMode;
  splitPct?: number;
  zoom: ZoomState;
  zoomResetKey?: string;
  keepPrevious?: boolean;
  labels: boolean;
  scores: boolean;
  truthBoxes: Img['boxes'];
  truthOnly: Set<number> | null;
  modelA: Model | null;
  predA: Prediction | null;
  keptA: Det[];
  visibleCountA: number;
  classesA: string[];
  onlyA: Set<number> | null;
  activeIdxA: number | null;
  selectedIdxA: number | null;
  predictingA: boolean;
  errorA: unknown;
  onHoverA: (b: Det | null) => void;
  onSelectA: (i: number) => void;
  modelB: Model | null;
  predB: Prediction | null;
  keptB: Det[];
  visibleCountB: number;
  classesB: string[];
  onlyB: Set<number> | null;
  activeIdxB: number | null;
  selectedIdxB: number | null;
  predictingB: boolean;
  errorB: unknown;
  weightsMissingB: boolean;
  badFileB: { name: string; why: string | null } | null;
  runOnB: RunOn;
  onHoverB: (b: Det | null) => void;
  onSelectB: (i: number) => void;
  onRetryB: () => void;
  onChooseWeightsB: () => void;
  onServerB: () => void;
  engine: BrowserEngine;
}

const clampPct = (v: number) => Math.max(0, Math.min(100, Math.round(v * 10) / 10));

export default function CompareStage(props: CompareStageProps) {
  const splitPct = bindable(props, 'splitPct', 50);
  const splitRoot = signal<HTMLDivElement | undefined>(undefined);
  const draggingSplit = signal(false);

  let dragPointer: number | null = null;
  let dragTarget: HTMLElement | null = null;
  let windowMoveCleanup: (() => void) | null = null;

  function stopSplitDrag() {
    if (dragPointer !== null && dragTarget) {
      try { dragTarget.releasePointerCapture?.(dragPointer); } catch {}
    }
    dragPointer = null;
    dragTarget = null;
    draggingSplit.set(false);
    windowMoveCleanup?.();
    windowMoveCleanup = null;
  }

  onCleanup(stopSplitDrag);
  onWindow('blur', stopSplitDrag);
  effect(() => { void props.view; stopSplitDrag(); });

  function updateSplitFromClientX(clientX: number) {
    const r = splitRoot.peek()?.getBoundingClientRect();
    if (r && r.width > 0) splitPct.set(clampPct(((clientX - r.left) / r.width) * 100));
  }

  function onDividerDown(e: PointerEvent) {
    if (e.button !== 0 || dragPointer !== null) return;
    e.preventDefault();
    e.stopPropagation();
    dragPointer = e.pointerId;
    dragTarget = e.currentTarget as HTMLElement | null;
    draggingSplit.set(true);
    updateSplitFromClientX(e.clientX);
    try { dragTarget?.setPointerCapture?.(e.pointerId); } catch {}
    const onMove = (ev: PointerEvent) => { if (ev.pointerId === dragPointer) updateSplitFromClientX(ev.clientX); };
    const onUp = (ev: PointerEvent) => { if (ev.pointerId === dragPointer) stopSplitDrag(); };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    windowMoveCleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
  }

  function onDividerKey(e: KeyboardEvent) {
    const step = e.shiftKey ? 10 : 2;
    const next =
      e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? splitPct.peek() - step
        : e.key === 'ArrowRight' || e.key === 'ArrowUp' ? splitPct.peek() + step
          : e.key === 'PageDown' ? splitPct.peek() - 10
            : e.key === 'PageUp' ? splitPct.peek() + 10
              : e.key === 'Home' ? 0
                : e.key === 'End' ? 100
                  : null;
    if (next === null) return;
    e.preventDefault();
    splitPct.set(clampPct(next));
  }

  const resetKey = () => props.zoomResetKey ?? sourceImageKey(props.source);

  const paneCaption = (side: 'A' | 'B') => {
    const isB = side === 'B';
    const model = () => (isB ? props.modelB : props.modelA);
    const pred = () => (isB ? props.predB : props.predA);
    const count = () => (isB ? props.visibleCountB : props.visibleCountA);
    const predicting = () => (isB ? props.predictingB : props.predictingA);
    const err = () => (isB ? props.errorB : props.errorA);
    return (
      <div class="pane-badge num" class:b={isB}>
        <span class="side-dot" class:b={isB}>{side}</span>
        <span class="pane-model truncate" title={model()?.name ?? `Model ${side}`}>{model()?.name ?? `Model ${side}`}</span>
        <span class="pane-stat">{predicting() ? '…' : err() ? 'Failed' : pred() ? `${count()} · ${ms(pred()!.timing.total_ms)}` : '—'}</span>
      </div>
    );
  };

  const renderPane = (side: 'A' | 'B') => {
    const isB = side === 'B';
    const kept = () => (isB ? props.keptB : props.keptA);
    const pred = () => (isB ? props.predB : props.predA);
    const model = () => (isB ? props.modelB : props.modelA);
    return (
      <ZoomStage resetKey={resetKey()} imageWidth={props.dims.width} imageHeight={props.dims.height} zoom={props.zoom} hideHud>
        <DetectionView
          src={props.src}
          width={props.dims.width}
          height={props.dims.height}
          boxes={pred() ? kept() : []}
          truth={props.truthBoxes}
          truthOnly={props.truthOnly}
          classes={isB ? props.classesB : props.classesA}
          labels={props.labels}
          scores={props.scores}
          only={isB ? props.onlyB : props.onlyA}
          active={isB ? props.activeIdxB : props.activeIdxA}
          selected={isB ? props.selectedIdxB : props.selectedIdxA}
          onhover={(i) => (isB ? props.onHoverB : props.onHoverA)(i === null ? null : (kept()[i] ?? null))}
          onselect={isB ? props.onSelectB : props.onSelectA}
          onload={isB ? undefined : props.onImageLoad}
          keepPrevious={props.keepPrevious}
          alt={`${props.sourceName} — Model ${side} (${model()?.name ?? side})`}
        />
      </ZoomStage>
    );
  };

  const bStatusOverlay = (floating: boolean) => {
    const cls = floating ? 'b-banner' : 'b-veil';
    return (
      <>
        {props.predictingB ? (
          <span class="busy b" role="status">
            {props.runOnB === 'server' || hub.api.mock ? `Detecting with ${props.modelB?.name}…` : PHASE_TEXT[props.engine.phase] || 'Starting…'}
          </span>
        ) : props.errorB && !props.predB ? (
          <div class={cls} role="alert">
            <span>Model B failed: {errorDetail(props.errorB)}</span>
            <div class="b-veil-actions">
              <Button size="sm" variant="secondary" onclick={props.onRetryB}>Retry B</Button>
            </div>
          </div>
        ) : !props.predB && (props.weightsMissingB || props.badFileB) ? (
          <div class={cls} role="alert">
            <span>
              {props.badFileB
                ? props.badFileB.why
                  ? `${props.badFileB.name} could not be loaded: ${props.badFileB.why}`
                  : `${props.badFileB.name} is not a .folo weights file.`
                : `Model B (${props.modelB?.name ?? 'B'}) needs its .folo weights file.`}
            </span>
            <div class="b-veil-actions">
              <Button size="sm" variant="primary" icon={FileUp} onclick={props.onChooseWeightsB}>Choose .folo</Button>
              <Button size="sm" onclick={props.onServerB}>Run on server</Button>
            </div>
          </div>
        ) : null}
      </>
    );
  };

  return (
    <>
      {props.view === 'side-by-side' ? (
        <div class="compare-grid" data-compare-view="side-by-side">
          <div class="compare-pane" data-compare-side="a">
            {renderPane('A')}
            {paneCaption('A')}
          </div>
          <div class="compare-pane" data-compare-side="b">
            {renderPane('B')}
            {paneCaption('B')}
            {bStatusOverlay(false)}
          </div>
          <ZoomHud zoom={props.zoom} elevated />
        </div>
      ) : (
        <div class="split-root" class:dragging={draggingSplit.get()} ref={splitRoot} data-compare-view="split">
          <div class="split-layer back" data-compare-side="b">{renderPane('B')}</div>
          <div class="split-layer front" data-compare-side="a" style={{ clipPath: `inset(0 ${100 - splitPct.get()}% 0 0)` }}>
            {renderPane('A')}
          </div>
          <div class="split-badge-left">{paneCaption('A')}</div>
          <div class="split-badge-right">{paneCaption('B')}</div>
          <span class="split-line" aria-hidden="true" style={{ left: `${splitPct.get()}%` }}></span>
          <div
            class="split-divider"
            role="slider"
            tabindex={0}
            aria-label="Compare split position"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(splitPct.get())}
            aria-valuetext={`${Math.round(splitPct.get())}% Model A, ${100 - Math.round(splitPct.get())}% Model B`}
            style={{ left: `${splitPct.get()}%` }}
            onpointerdown={onDividerDown}
            onlostpointercapture={stopSplitDrag}
            onkeydown={onDividerKey}
          >
            <span class="split-handle" aria-hidden="true"><ArrowLeftRight size={14} strokeWidth={2} /></span>
          </div>
          <ZoomHud zoom={props.zoom} elevated />
          {bStatusOverlay(true)}
        </div>
      )}
    </>
  );
}

css`
  .compare-grid { position: relative; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 2px; width: 100%; height: 100%; background: var(--line-default); }
  .compare-pane { position: relative; min-width: 0; min-height: 0; width: 100%; height: 100%; background: var(--bg-inset); overflow: hidden; }
  .pane-badge {
    position: absolute; top: var(--space-2); left: var(--space-2); z-index: 2;
    display: inline-flex; align-items: center; gap: 6px; max-width: calc(100% - var(--space-4));
    padding: 2px var(--space-2) 2px 4px; border-radius: var(--radius-sm);
    background: color-mix(in srgb, var(--bg-overlay) 90%, transparent); border: 1px solid var(--line-default);
    box-shadow: var(--shadow-sm); font-size: var(--type-sm-size); line-height: var(--type-sm-line);
    color: var(--text-primary); pointer-events: none;
  }
  .side-dot {
    display: inline-grid; place-items: center; width: 18px; height: 18px; border-radius: var(--radius-xs);
    background: var(--accent-solid); color: var(--accent-on); font-weight: var(--weight-semibold); flex-shrink: 0;
  }
  .side-dot.b { background: var(--info-solid); color: var(--text-inverse); }
  .pane-model { min-width: 0; font-weight: var(--weight-medium); }
  .pane-stat { color: var(--text-secondary); white-space: nowrap; flex-shrink: 0; }
  .split-root { position: relative; width: 100%; height: 100%; overflow: hidden; background: var(--bg-inset); }
  .split-root.dragging { user-select: none; cursor: ew-resize; }
  .split-layer { position: absolute; inset: 0; width: 100%; height: 100%; }
  .split-layer.front { z-index: 1; }
  .split-badge-left, .split-badge-right { position: absolute; top: var(--space-2); z-index: 3; max-width: calc(50% - var(--space-4)); pointer-events: none; }
  .split-badge-left { left: var(--space-2); }
  .split-badge-right { right: var(--space-2); }
  .split-badge-left .pane-badge, .split-badge-right .pane-badge { position: static; max-width: 100%; }
  .split-line {
    position: absolute; top: 0; bottom: 0; z-index: 3; width: 2px; margin-left: -1px;
    background: var(--accent-line); box-shadow: 0 0 0 1px var(--class-halo); pointer-events: none;
  }
  .split-divider {
    position: absolute; top: 40px; bottom: 64px; z-index: 4; width: 28px;
    margin-left: -14px; /* grid-ok: centers 28px grab target on split line */
    display: flex; align-items: center; justify-content: center; cursor: ew-resize; touch-action: none;
  }
  .split-divider:focus-visible { outline: none; }
  .split-divider:focus-visible .split-handle { outline: 2px solid var(--focus); outline-offset: 2px; }
  .split-handle {
    position: relative; display: grid; place-items: center; width: 28px; height: 28px;
    border-radius: var(--radius-full); background: var(--bg-overlay); border: 1px solid var(--accent-line);
    color: var(--text-primary); box-shadow: var(--shadow-md);
  }
  .busy.b {
    position: absolute; bottom: var(--space-2); left: var(--space-2); z-index: 5;
    padding: 2px var(--space-2); border-radius: var(--radius-sm); background: var(--bg-overlay);
    box-shadow: var(--shadow-md); font-size: var(--type-sm-size); color: var(--text-secondary);
  }
  .b-veil {
    position: absolute; inset: 0; z-index: 3; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: var(--space-2); padding: var(--space-4);
    background: color-mix(in srgb, var(--bg-inset) 82%, transparent);
    font-size: var(--type-sm-size); color: var(--text-secondary); text-align: center;
  }
  .b-banner {
    position: absolute; right: var(--space-2); top: 44px; z-index: 5; display: flex; flex-direction: column;
    gap: var(--space-2); max-width: min(320px, calc(100% - var(--space-4))); padding: var(--space-2) var(--space-3);
    border-radius: var(--radius-md); background: var(--bg-overlay); border: 1px solid var(--line-default);
    box-shadow: var(--shadow-md); font-size: var(--type-sm-size); color: var(--text-secondary);
  }
  .b-veil-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: var(--space-2); }
  @media (max-width: 767px) {
    .compare-grid { grid-template-columns: minmax(0, 1fr); grid-template-rows: repeat(2, minmax(180px, 1fr)); }
    .split-divider { width: 44px; margin-left: -22px; /* grid-ok: centers 44px touch target on split line */ }
    .split-handle { width: 32px; height: 32px; }
  }
`;
