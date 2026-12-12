/**
 * Visual A/B comparison viewport (`CompareStage`: Side-by-side & interactive Split-overlay curtain sharing one
 * synchronized image-space `ZoomState`) and `CompareSummaryPanel` (deltas, class-diff filters, and A/B export).
 */
import ArrowLeftRight from '$icons/arrow-left-right';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import FileUp from '$icons/file-up';
import { bindable, computed, css, effect, For, onCleanup, onWindow, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { DatasetImage as Img, Model, Prediction } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import DetectionView from '$lib/detect/DetectionView';
import { ms } from '$lib/format';
import { PHASE_TEXT, type BrowserEngine } from '$lib/inference/browser';
import Button from '$lib/ui/Button';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import { errorDetail } from '$lib/ui/toast';
import { sourceImageKey, type Det, type RunOn, type Source } from './predict';
import { Swatch } from './Rail';
import { formatLatencyComparison, formatSignedDelta, type CompareClassPresence, type CompareSummary, type CompareViewMode } from './useCompare';
import ZoomStage, { panWithKeys, splitGeometry, visibleLabelSlice, ZoomHud, type ZoomState } from './ZoomStage';

export interface ComparePaneData {
  model: Model | null; pred: Prediction | null; kept: Det[]; visibleCount: number; classes: string[];
  only: Set<number> | null; activeIdx: number | null; selectedIdx: number | null; predicting: boolean;
  error: unknown; onHover: (b: Det | null) => void; onSelect: (i: number) => void;
}

export interface CompareStageProps {
  source: Source; src: string | null; dims: { width: number; height: number }; sourceName: string;
  onImageLoad?: (ok: boolean) => void; view: CompareViewMode; splitPct?: number; zoom: ZoomState;
  zoomResetKey?: string; keepPrevious?: boolean; labels: boolean; scores: boolean;
  truthBoxes: Img['boxes']; truthOnly: Set<number> | null; sideA: ComparePaneData; sideB: ComparePaneData;
  weightsMissingB: boolean; badFileB: { name: string; why: string | null } | null; runOnB: RunOn;
  onRetryB: () => void; onChooseWeightsB: () => void; onServerB: () => void; engine: BrowserEngine;
}

const clampPct = (v: number) => Math.max(0, Math.min(100, Math.round(v * 10) / 10));

export default function CompareStage(props: CompareStageProps) {
  const splitPct = bindable(props, 'splitPct', 50);
  const split = computed(() => splitGeometry({
    splitPct: splitPct.get(), viewportW: props.zoom.viewportW.get(), viewportH: props.zoom.viewportH.get(),
    imgW: props.dims.width, imgH: props.dims.height, z: props.zoom.z.get(), nx: props.zoom.nx.get(),
  }));
  const splitRoot = signal<HTMLDivElement | undefined>(undefined), draggingSplit = signal(false);
  let dragPointer: number | null = null, dragTarget: HTMLElement | null = null, windowMoveCleanup: (() => void) | null = null;

  function stopSplitDrag() {
    if (dragPointer !== null && dragTarget) { try { dragTarget.releasePointerCapture?.(dragPointer); } catch {} }
    dragPointer = null; dragTarget = null; draggingSplit.set(false);
    windowMoveCleanup?.(); windowMoveCleanup = null;
  }

  onCleanup(stopSplitDrag);
  onWindow('blur', stopSplitDrag);
  effect(() => { void props.view; stopSplitDrag(); });

  function onDividerDown(e: PointerEvent) {
    if (e.button !== 0 || dragPointer !== null) return;
    e.preventDefault(); e.stopPropagation();
    dragPointer = e.pointerId; dragTarget = e.currentTarget as HTMLElement | null; draggingSplit.set(true);
    // The grip stays inset at each extreme. Anchor the drag where it was
    // grabbed, then map each remaining distance to the corresponding edge.
    const start = splitPct.peek(), x = e.clientX, bounds = splitRoot.peek()?.getBoundingClientRect();
    const { left, right } = split.peek();
    dragTarget?.focus({ preventScroll: true });
    try { dragTarget?.setPointerCapture?.(e.pointerId); } catch {}
    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== dragPointer || !bounds?.width) return;
      const dx = ev.clientX - x;
      const reach = dx < 0 ? x - (bounds.left + left * bounds.width / 100) : bounds.left + right * bounds.width / 100 - x;
      splitPct.set(clampPct(start + (dx / Math.max(1, reach)) * (dx < 0 ? start : 100 - start)));
    };
    const onUp = (ev: PointerEvent) => { if (ev.pointerId === dragPointer) stopSplitDrag(); };
    window.addEventListener('pointermove', onMove); window.addEventListener('pointerup', onUp); window.addEventListener('pointercancel', onUp);
    windowMoveCleanup = () => { window.removeEventListener('pointermove', onMove); window.removeEventListener('pointerup', onUp); window.removeEventListener('pointercancel', onUp); };
  }

  function onDividerKey(e: KeyboardEvent) {
    const step = e.shiftKey ? 10 : 2;
    const next = e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? splitPct.peek() - step : e.key === 'ArrowRight' || e.key === 'ArrowUp' ? splitPct.peek() + step : e.key === 'PageDown' ? splitPct.peek() - 10 : e.key === 'PageUp' ? splitPct.peek() + 10 : e.key === 'Home' ? 0 : e.key === 'End' ? 100 : null;
    if (next === null) return;
    e.preventDefault(); splitPct.set(clampPct(next));
  }

  const resetKey = () => props.zoomResetKey ?? sourceImageKey(props.source);
  const dataOf = (side: 'A' | 'B') => (side === 'B' ? props.sideB : props.sideA);

  const paneCaption = (side: 'A' | 'B') => {
    const isB = side === 'B', d = () => dataOf(side);
    return (
      <div class="pane-badge num" class:b={isB}>
        <span class="side-dot" class:b={isB}>{side}</span>
        <span class="pane-model truncate" title={d().model?.name ?? `Model ${side}`}>{d().model?.name ?? `Model ${side}`}</span>
        <span class="pane-stat">{d().predicting ? '…' : d().error ? 'Failed' : d().pred ? `${d().visibleCount} ${d().visibleCount === 1 ? 'box' : 'boxes'} · ${ms(d().pred!.timing.total_ms)}` : '—'}</span>
      </div>
    );
  };

  const renderPane = (side: 'A' | 'B') => {
    const isB = side === 'B', d = () => dataOf(side);
    return (
      <ZoomStage resetKey={resetKey()} imageWidth={props.dims.width} imageHeight={props.dims.height} zoom={props.zoom} hideHud panLabel={props.view === 'split' ? false : `Pan linked images from Model ${side}`}>
        <DetectionView
          src={props.src} width={props.dims.width} height={props.dims.height} boxes={d().pred ? d().kept : []}
          truth={props.truthBoxes} truthOnly={props.truthOnly} classes={d().classes} labels={props.labels} scores={props.scores}
          only={d().only} active={d().activeIdx} selected={d().selectedIdx}
          labelSlice={visibleLabelSlice(props.zoom, props.dims.width, props.dims.height,
            props.view !== 'split' ? undefined : isB ? [split.get().imagePct, split.get().end] : [split.get().start, split.get().imagePct])}
          onhover={(i) => d().onHover(i === null ? null : (d().kept[i] ?? null))} onselect={d().onSelect}
          onload={isB ? undefined : props.onImageLoad} keepPrevious={props.keepPrevious}
          alt={`${props.sourceName} — Model ${side} (${d().model?.name ?? side})`}
        />
      </ZoomStage>
    );
  };

  const bStatusOverlay = (floating: boolean) => {
    const cls = floating ? 'b-banner' : 'b-veil', b = () => props.sideB;
    return (
      <>
        {b().predicting ? (
          <span class="busy b" role="status">{props.runOnB === 'server' || hub.api.mock ? `Detecting with ${b().model?.name}…` : PHASE_TEXT[props.engine.phase] || 'Starting…'}</span>
        ) : b().error && !b().pred ? (
          <div class={cls} role="alert">
            <span>Model B failed: {errorDetail(b().error)}</span>
            <div class="b-veil-actions"><Button size="sm" variant="secondary" onclick={props.onRetryB}>Retry B</Button></div>
          </div>
        ) : !b().pred && (props.weightsMissingB || props.badFileB) ? (
          <div class={cls} role="alert">
            <span>
              {props.badFileB
                ? props.badFileB.why ? `${props.badFileB.name} could not be loaded: ${props.badFileB.why}` : `${props.badFileB.name} is not a .folo weights file.`
                : `Model B (${b().model?.name ?? 'B'}) needs its .folo weights file.`}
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

  const tools = () => (
    <div class="compare-tools">
      <span class="zoom-label num">{props.view === 'split' ? `A ${Math.round(splitPct.get())}% · B ${100 - Math.round(splitPct.get())}%` : 'Linked zoom'}</span>
      <ZoomHud zoom={props.zoom} elevated />
    </div>
  );

  return (
    <>
      {props.view === 'side-by-side' ? (
        <div class="compare-grid" data-compare-view="side-by-side">
          <div class="compare-pane" data-compare-side="a">{paneCaption('A')}{renderPane('A')}</div>
          <div class="compare-pane" data-compare-side="b">{paneCaption('B')}{renderPane('B')}{bStatusOverlay(false)}</div>
          {tools()}
        </div>
      ) : (
        <div class="split-root" data-compare-view="split">
          <div class="split-captions">{paneCaption('A')}{paneCaption('B')}</div>
          <div class="split-scene" class:dragging={draggingSplit.get()} ref={splitRoot}
            role="group" aria-label="Split comparison" tabindex={props.zoom.z.get() > 1.001 ? 0 : undefined}
            aria-description={props.zoom.z.get() > 1.001 ? 'Arrow keys pan both images, Shift moves farther, Home centers them.' : undefined}
            onkeydown={(e) => { if (!draggingSplit.get()) panWithKeys(e, props.zoom, props.dims.width, props.dims.height); }}>
            <div class="split-layer back" data-compare-side="b">{renderPane('B')}</div>
            <div class="split-layer front" data-compare-side="a" style={{ clipPath: `inset(0 ${100 - split.get().divider}% 0 0)` }}>{renderPane('A')}</div>
            <span class="split-line" aria-hidden="true" style={{ left: `${split.get().divider}%` }}></span>
            <div class="split-divider" role="slider" tabindex={0} aria-label="Compare split position" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(splitPct.get())} aria-valuetext={`${Math.round(splitPct.get())}% Model A, ${100 - Math.round(splitPct.get())}% Model B`} style={{ left: `clamp(var(--grip-inset), ${split.get().divider}%, 100% - var(--grip-inset))` }} onpointerdown={onDividerDown} onlostpointercapture={stopSplitDrag} onkeydown={onDividerKey}>
              <span class="split-handle" aria-hidden="true"><ArrowLeftRight size={14} strokeWidth={2} /></span>
            </div>
            {bStatusOverlay(true)}
          </div>
          {tools()}
        </div>
      )}
    </>
  );
}

export function CompareSummaryPanel(props: {
  rail?: boolean; summary: CompareSummary; modelAName: string; modelBName: string; hasAnyResult: boolean;
  predictingA: boolean; predictingB: boolean; inspectSide: 'a' | 'b'; onInspectSide: (side: 'a' | 'b') => void;
  canExport?: boolean; exportingPng?: boolean; onExportSideBySidePng?: () => void; onExportCompareJson?: () => void;
}) {
  const countText = (n: number | null) => (n === null ? '—' : String(n));
  const diffFilter = signal<'all' | CompareClassPresence>('all');

  effect(() => {
    const diff = props.summary.classDiff, f = diffFilter.peek();
    if (!diff || (f === 'both' && !diff.both.length) || (f === 'only-a' && !diff.onlyA.length) || (f === 'only-b' && !diff.onlyB.length)) diffFilter.set('all');
  });

  const filteredClasses = computed(() => {
    const f = diffFilter.get();
    return f === 'all' || !props.summary.classDiff ? props.summary.classes : props.summary.classes.filter((r) => r.presence === f);
  });

  const diffPill = (bucket: CompareClassPresence, label: string, count: () => number, extra = '') => (
    <button type="button" class={extra ? `diff-pill ${extra}` : 'diff-pill'} class:on={diffFilter.get() === bucket} aria-pressed={diffFilter.get() === bucket} disabled={!count()} onclick={() => diffFilter.set(diffFilter.peek() === bucket ? 'all' : bucket)}>
      <span>{label}</span> <b class="num">{count()}</b>
    </button>
  );

  const body = () => (
    <div class="ab-sum">
      {!props.hasAnyResult ? (
        <p class="hint">{props.predictingA || props.predictingB ? 'Running both models…' : 'Load an image to compare Model A and Model B.'}</p>
      ) : (
        <>
          <div class="kpis num">
            <div class="kpi">
              <span class="k-label">Detections</span>
              <div class="k-vals">
                <span><span class="tag-a">A</span> <b>{countText(props.summary.countA)}</b></span><span class="vs">vs</span>
                <span><span class="tag-b">B</span> <b>{countText(props.summary.countB)}</b></span>
                {props.summary.countDelta !== null ? <span class="delta" class:zero={props.summary.countDelta === 0} data-fact>Δ {formatSignedDelta(props.summary.countDelta)}</span> : null}
              </div>
            </div>
            <div class="kpi">
              <span class="k-label">Latency</span>
              <div class="k-vals">
                <span><span class="tag-a">A</span> <b>{props.summary.latencyA !== null ? ms(props.summary.latencyA) : '—'}</b></span><span class="vs">vs</span>
                <span><span class="tag-b">B</span> <b>{props.summary.latencyB !== null ? ms(props.summary.latencyB) : '—'}</b></span>
              </div>
              <span class="k-sub">{formatLatencyComparison(props.summary)}</span>
            </div>
          </div>

          {props.summary.classDiff && props.summary.classes.length ? (
            <div class="diff-strip" role="group" aria-label="Filter classes by model overlap" data-class-diff>
              {diffPill('both', 'Both', () => props.summary.classDiff!.both.length)}
              {diffPill('only-a', 'Only A', () => props.summary.classDiff!.onlyA.length, 'only-a')}
              {diffPill('only-b', 'Only B', () => props.summary.classDiff!.onlyB.length, 'only-b')}
            </div>
          ) : null}

          {filteredClasses.get().length ? (
            <div class="cls-wrap">
              <table class="table dense cls-table">
                <thead><tr><th scope="col">Class</th><th scope="col" class="r">A</th><th scope="col" class="r">B</th><th scope="col" class="r">Δ</th></tr></thead>
                <tbody>
                  <For each={filteredClasses.get()} key={(r) => r.name}>
                    {(r) => (
                      <tr>
                        <td class="lead">
                          <span class="cls">
                            <Swatch color={classColor(r().colorClass)} /><span class="truncate">{r().name}</span>
                            {r().presence === 'only-a' ? <span class="only-tag only-a" title="Detected only by Model A">A</span> : r().presence === 'only-b' ? <span class="only-tag only-b" title="Detected only by Model B">B</span> : null}
                          </span>
                        </td>
                        <td class="r num">{countText(r().countA)}</td><td class="r num">{countText(r().countB)}</td>
                        <td class="r num d-cell" class:zero={!r().delta}>{formatSignedDelta(r().delta)}</td>
                      </tr>
                    )}
                  </For>
                </tbody>
              </table>
            </div>
          ) : (
            <p class="hint">
              {props.summary.classes.length ? 'No classes in this filter.' : props.summary.countA !== null && props.summary.countB !== null ? 'Neither model kept any detections at the current thresholds.' : 'No detections kept yet at the current thresholds.'}
            </p>
          )}

          {props.onExportSideBySidePng || props.onExportCompareJson ? (
            <div class="exp-row" data-compare-export>
              {props.onExportSideBySidePng ? <Button size="sm" icon={Download} disabled={!props.canExport || !!props.exportingPng} loading={!!props.exportingPng} onclick={props.onExportSideBySidePng}>Side-by-side PNG</Button> : null}
              {props.onExportCompareJson ? <Button size="sm" icon={FileJson} disabled={!props.canExport} onclick={props.onExportCompareJson}>Compare JSON</Button> : null}
            </div>
          ) : null}

          <div class="inspect-row">
            <span class="k-label">Inspect table</span>
            <Segmented label="Inspect detections for" size="sm" value={props.inspectSide} onchange={props.onInspectSide} options={[
              { value: 'a', label: 'Model A', meta: props.summary.countA !== null ? String(props.summary.countA) : undefined },
              { value: 'b', label: 'Model B', meta: props.summary.countB !== null ? String(props.summary.countB) : undefined },
            ]} />
          </div>
        </>
      )}
    </div>
  );

  return props.rail ? body() : <div class="ab-sum-panel"><Panel title="A/B Summary" meta={`${props.modelAName} vs ${props.modelBName}`} divided>{body()}</Panel></div>;
}

css`
  .compare-grid, .split-root { position: relative; display: grid; width: 100%; height: 100%; background: var(--bg-inset); }
  .compare-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); grid-template-rows: minmax(0, 1fr) auto; gap: 1px; background: var(--line-default); }
  .compare-pane { position: relative; display: grid; grid-template-rows: auto minmax(0, 1fr); min-width: 0; min-height: 0; background: var(--bg-inset); overflow: hidden; }
  .pane-badge {
    display: flex; align-items: center; gap: 6px; min-width: 0; min-height: 32px;
    padding: var(--space-1) var(--space-2); background: var(--bg-panel); border-bottom: 1px solid var(--line-subtle);
    font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary);
  }
  .compare-tools {
    grid-column: 1 / -1; display: flex; align-items: center; justify-content: space-between; gap: var(--space-2);
    padding: var(--space-1) var(--space-2); background: var(--bg-panel); border-top: 1px solid var(--line-subtle);
  }
  .zoom-label { color: var(--text-secondary); font-size: var(--type-sm-size); }
  .compare-tools :global(.zoom-hud) { position: static; box-shadow: none; }
  .side-dot {
    display: inline-grid; place-items: center; width: 18px; height: 18px; border-radius: var(--radius-xs);
    background: var(--accent-solid); color: var(--accent-on); font-weight: var(--weight-semibold); flex-shrink: 0;
  }
  .side-dot.b { background: var(--info-muted); color: var(--info-text); }
  .pane-model { min-width: 0; font-weight: var(--weight-medium); }
  .pane-stat { margin-left: auto; color: var(--text-secondary); white-space: nowrap; flex-shrink: 0; }
  .split-root { grid-template-rows: auto minmax(0, 1fr) auto; overflow: hidden; }
  .split-captions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .split-captions .pane-badge.b { border-left: 1px solid var(--line-default); }
  .split-scene { position: relative; min-height: 0; overflow: hidden; }
  .split-scene:focus-visible::after { content: ''; position: absolute; inset: 0; z-index: 4; border: 2px solid var(--focus); box-shadow: inset 0 0 0 1px var(--bg-inset); pointer-events: none; }
  .split-scene.dragging { user-select: none; cursor: ew-resize; }
  .split-layer { position: absolute; inset: 0; width: 100%; height: 100%; }
  .split-layer.front { z-index: 1; }
  .split-line { position: absolute; top: 0; bottom: 0; z-index: 3; width: 2px; margin-left: -1px; background: var(--accent-line); box-shadow: 0 0 0 1px var(--class-halo); pointer-events: none; }
  .split-divider {
    --grip-inset: 20px; position: absolute; top: 0; bottom: 0; z-index: 4; width: 28px;
    margin-left: -14px; /* grid-ok: centers 28px grab target on split line */
    display: flex; align-items: center; justify-content: center; cursor: ew-resize; touch-action: none;
  }
  .split-divider:focus-visible { outline: none; }
  .split-divider:focus-visible .split-handle { outline: 2px solid var(--focus); outline-offset: 2px; }
  .split-handle { position: relative; display: grid; place-items: center; width: 28px; height: 28px; border-radius: var(--radius-full); background: var(--bg-overlay); border: 1px solid var(--accent-line); color: var(--text-primary); box-shadow: var(--shadow-md); }
  .busy.b { position: absolute; bottom: var(--space-2); left: var(--space-2); z-index: 5; padding: 2px var(--space-2); border-radius: var(--radius-sm); background: var(--bg-overlay); box-shadow: var(--shadow-md); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .b-veil { position: absolute; inset: 0; z-index: 3; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-2); padding: var(--space-4); background: color-mix(in srgb, var(--bg-inset) 82%, transparent); font-size: var(--type-sm-size); color: var(--text-secondary); text-align: center; }
  .b-banner { position: absolute; right: var(--space-2); top: 44px; z-index: 5; display: flex; flex-direction: column; gap: var(--space-2); max-width: min(320px, calc(100% - var(--space-4))); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); background: var(--bg-overlay); border: 1px solid var(--line-default); box-shadow: var(--shadow-md); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .b-veil-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: var(--space-2); }
  .ab-sum { display: grid; gap: var(--space-3); }
  .ab-sum-panel { order: 2; }
  .hint, .k-label { color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .kpis { display: grid; gap: var(--space-2); }
  .kpi { display: grid; gap: 2px; padding: var(--space-2) var(--space-3); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle); }
  .k-vals { display: flex; align-items: baseline; flex-wrap: wrap; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .k-vals b { color: var(--text-primary); font-weight: var(--weight-semibold); }
  .k-sub { color: var(--text-secondary); font-size: var(--type-sm-size); }
  .vs { color: var(--text-tertiary); }
  .tag-a, .tag-b { display: inline-block; font-weight: var(--weight-semibold); margin-right: 2px; }
  .tag-a { color: var(--accent-text); }
  .tag-b { color: var(--info-text); }
  .delta { margin-left: auto; padding: 0 6px; border-radius: var(--radius-xs); font-weight: var(--weight-medium); background: var(--bg-raised); color: var(--text-secondary); }
  .d-cell { color: var(--text-primary); }
  .delta.zero, .d-cell.zero { color: var(--text-tertiary); }
  .cls-wrap { margin: 0 calc(-1 * var(--space-2)); max-height: 200px; overflow-y: auto; }
  .cls-table .cls { display: flex; align-items: center; gap: var(--space-2); max-width: 140px; }
  .diff-strip { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-1); }
  .diff-pill {
    display: inline-flex; align-items: center; justify-content: space-between; gap: var(--space-1); min-height: 28px;
    padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-subtle); background: var(--bg-inset);
    color: var(--text-secondary); font-size: var(--type-sm-size); cursor: pointer;
    transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard);
  }
  .diff-pill:hover:not(:disabled) { border-color: var(--line-strong); color: var(--text-primary); }
  .diff-pill.on { border-color: var(--line-strong); background: var(--bg-raised); color: var(--text-primary); }
  .diff-pill:disabled { opacity: 0.5; cursor: default; }
  .diff-pill b { font-weight: var(--weight-semibold); color: var(--text-primary); }
  .diff-pill.only-a b, .only-tag.only-a { color: var(--accent-text); }
  .diff-pill.only-b b, .only-tag.only-b { color: var(--info-text); }
  .only-tag { flex-shrink: 0; padding: 0 4px; border-radius: var(--radius-xs); font-size: var(--type-sm-size); font-weight: var(--weight-semibold); background: var(--bg-raised); }
  .exp-row { display: flex; flex-wrap: wrap; gap: var(--space-2); }
  .inspect-row { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  @media (pointer: coarse) {
    .diff-pill, .b-veil-actions :global(.btn), .exp-row :global(.btn) { min-height: 44px; }
  }
  @media (max-width: 767px) {
    /* Keep the drag affordance clear of the centre of the sample and its labels. */
    .split-handle { top: max(0px, 50% - 28px); }
    .compare-grid { grid-template-columns: minmax(0, 1fr); grid-template-rows: repeat(2, minmax(0, 1fr)) auto; }
    .split-captions .pane-badge { display: grid; grid-template-columns: auto minmax(0, 1fr); row-gap: 0; }
    .split-captions .pane-stat { grid-column: 2; margin-left: 0; }
    .ab-sum-panel :global(.title) { flex-wrap: wrap; row-gap: 0; white-space: normal; overflow-wrap: anywhere; }
    .ab-sum-panel :global(.meta) { flex: 1 1 auto; }
  }
  @media (max-width: 767px), (pointer: coarse) {
    .split-divider { --grip-inset: 24px; width: 44px; margin-left: -22px; /* grid-ok: centers 44px touch target on split line */ }
    .split-handle { width: 32px; height: 32px; }
  }
`;
