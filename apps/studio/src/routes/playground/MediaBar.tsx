// Inline video/webcam transport & ByteTrack status bar (`MediaBar`) and real-time canvas renderer (`LiveMediaCanvas`).
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import CircleStop from '$icons/circle-stop';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import Play from '$icons/play';
import RefreshCw from '$icons/refresh-cw';
import RotateCcw from '$icons/rotate-ccw';
import Scan from '$icons/scan';
import ScanSearch from '$icons/scan-search';
import Square from '$icons/square';
import TriangleAlert from '$icons/triangle-alert';
import { createUniqueId, css, effect, For, onCleanup, signal } from 'fw';
import type { ViewBox } from '$lib/detect/DetectionView';
import Button from '$lib/ui/Button';
import Slider from '$lib/ui/Slider';
import Switch from '$lib/ui/Switch';
import { tooltip } from '$lib/ui/tooltip';
import { drawAnnotations } from './export';
import { formatMediaTime, frameIndexAt, totalFramesFor, type MediaSession } from './media';
import type { TrackingController, TrackTrail } from './tracking';

type VideoAction = 'step-back' | 'step-fwd' | 'detect';

export function LiveMediaCanvas(props: {
  video: HTMLVideoElement | undefined; mode: 'webcam' | 'video'; active: boolean; starting?: boolean; paused?: boolean;
  preview?: boolean; renderTick?: number; error?: string | null; boxes: readonly ViewBox[]; trails?: readonly TrackTrail[];
  classes: readonly string[]; labels: boolean; scores: boolean; fps: number; latencyMs: number;
  onRetry?: () => void; onDismiss?: () => void;
}) {
  const canvasEl = signal<HTMLCanvasElement | undefined>(undefined);

  function paintOnce() {
    const canvas = canvasEl.peek(), video = props.video;
    if (!canvas || !video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    const w = video.videoWidth, h = video.videoHeight;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, w, h);
    drawAnnotations(ctx, { boxes: props.boxes, trails: props.trails, classes: props.classes, labels: props.labels, scores: props.scores }, { ox: 0, oy: 0, width: w, height: h });
  }

  effect(() => {
    void [canvasEl.get(), props.video, props.boxes, props.trails, props.classes, props.labels, props.scores, props.renderTick];
    const running = props.active && !props.paused && !props.error;
    paintOnce();
    if (!running) return;
    let raf = 0;
    const loop = () => { paintOnce(); raf = requestAnimationFrame(loop); };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  });

  return (
    <div class="live-wrap" data-live-media={props.mode}>
      {props.error ? (
        <div class="live-error" role="alert">
          <TriangleAlert size={20} strokeWidth={1.75} aria-hidden="true" />
          <p class="err-title">{props.mode === 'webcam' ? 'Camera unavailable' : 'Video unavailable'}</p>
          <p class="err-msg">{props.error}</p>
          <div class="err-actions">
            {props.mode === 'webcam' && props.onRetry ? <Button size="sm" variant="primary" icon={RefreshCw} onclick={props.onRetry}>Try again</Button> : null}
            {props.onDismiss ? <Button size="sm" variant="secondary" onclick={props.onDismiss}>Back to Playground</Button> : null}
          </div>
        </div>
      ) : props.starting ? (
        <div class="live-status" role="status"><span>Starting camera…</span></div>
      ) : (
        <>
          <canvas ref={canvasEl} class="live-canvas" aria-label={props.mode === 'webcam' ? 'Live webcam detection feed' : 'Playing video detection feed'}></canvas>
          <div class="live-hud num" aria-live="off">
            <span class="dot" class:paused={!!props.paused || !!props.preview} aria-hidden="true"></span>
            <span class="badge-label">{props.mode === 'webcam' ? (props.paused ? 'PAUSED' : 'LIVE') : props.preview ? 'PREVIEW' : 'PLAYING'}</span>
            {props.fps > 0 && !props.preview ? <span class="metric">{props.fps.toFixed(1)} FPS</span> : null}
            {props.latencyMs > 0 && !props.preview ? <span class="metric">{Math.round(props.latencyMs)} ms</span> : null}
          </div>
        </>
      )}
    </div>
  );
}

/** Dedicated component so Switch DOM identity stays stable (no keyboard focus loss when toggled or track count updates). */
function TrackControl(props: { tracking: TrackingController; uid: string }) {
  const tr = props.tracking, whyId = `${props.uid}-track-why`;
  return (
    <>
      {tr.enabled.get() ? <span class="live-stat num" data-track-count>{tr.activeCount.get()} {tr.activeCount.get() === 1 ? 'track' : 'tracks'}</span> : null}
      <span class="auto-wrap track-wrap" class:disabled={!tr.supported.get()} use:tooltip={tr.disabledReason.get() ?? undefined} data-track-toggle>
        <Switch label="Track IDs" checked={tr.enabled.get()} disabled={!tr.supported.get()} describedby={!tr.supported.get() && tr.disabledReason.get() ? whyId : undefined} onchange={(v) => tr.setEnabled(v)} />
      </span>
      {!tr.supported.get() && tr.disabledReason.get() ? <span class="sr-only" id={whyId}>{tr.disabledReason.get()}</span> : null}
    </>
  );
}

function TrackSummaryBar(props: { tracking: TrackingController }) {
  const tr = props.tracking, s = () => tr.summary.get();
  const classes = () => s().by_class.filter((c) => c.lasting_tracks > 0).sort((a, b) => b.lasting_tracks - a.lasting_tracks), topClasses = () => classes().slice(0, 4);
  const extraClasses = () => Math.max(0, classes().length - 4), hasObs = () => s().observations_recorded > 0;
  const canClear = () => hasObs() || s().active_tracks > 0 || s().frames_recorded > 0;

  return (
    <div class="track-strip" data-track-summary>
      <div class="track-stats num">
        <span class="track-metric" title="Unique IDs are those seen for at least one second. One object can get several." data-track-unique>
          {s().active_tracks} active · {s().lasting_tracks} unique {s().lasting_tracks === 1 ? 'ID' : 'IDs'}
          {hasObs() ? <span class="faint"> · {s().observations_recorded} obs{s().truncated ? ' (recent cap)' : ''}</span> : null}
        </span>
        {topClasses().length > 0 ? (
          <span class="track-classes" title={s().by_class.map((c) => `${c.class_name}: ${c.lasting_tracks} unique (${c.observations} obs)`).join(' · ')} data-track-classes>
            <For each={topClasses()} key={(c) => c.class_id}>{(c) => <span class="track-pill"><span class="truncate">{c().class_name}</span> <b>{c().lasting_tracks}</b></span>}</For>
            {extraClasses() > 0 ? <span class="track-pill faint">+{extraClasses()} more</span> : null}
          </span>
        ) : null}
      </div>
      <div class="track-actions">
        <Button size="sm" variant="ghost" icon={Download} disabled={!hasObs()} data-export-tracks="csv" aria-label="Export tracks CSV" onclick={() => tr.exportTracksCsv()}>Export tracks CSV</Button>
        <Button size="sm" variant="ghost" icon={FileJson} disabled={!hasObs()} data-export-tracks="json" aria-label="Export tracks JSON" onclick={() => tr.exportTracksJson()}>Export tracks JSON</Button>
        <Button size="sm" variant="ghost" icon={RotateCcw} disabled={!canClear()} data-clear-tracks aria-label="Clear tracks" onclick={() => tr.clearTracks()}>Clear tracks</Button>
      </div>
    </div>
  );
}

export default function MediaBar(props: { media: MediaSession; predicting: boolean; tracking?: TrackingController; onSendToVideoReview?: () => void }) {
  const m = props.media, uid = createUniqueId(), barEl = signal<HTMLDivElement | undefined>(undefined);
  let pendingFocus: { action: VideoAction; url: string | null; sawDisabled: boolean } | null = null, focusSeq = 0;

  function onUserNav(e: Event) {
    if (!pendingFocus) return;
    const t = e.target as Element | null;
    if ((e.type === 'focusin' && t === document.body) || t?.closest?.(`button[data-video-action="${pendingFocus.action}"]`)) return;
    cancelPendingFocus();
  }
  const detachNavListeners = () => { document.removeEventListener('pointerdown', onUserNav, true); document.removeEventListener('focusin', onUserNav, true); };
  function cancelPendingFocus() { focusSeq++; pendingFocus = null; detachNavListeners(); }
  function armPendingFocus(action: VideoAction, sawDisabled: boolean): number {
    const seq = ++focusSeq;
    pendingFocus = { action, url: m.videoUrl.peek(), sawDisabled };
    document.addEventListener('pointerdown', onUserNav, true); document.addEventListener('focusin', onUserNav, true);
    return seq;
  }
  onCleanup(cancelPendingFocus);

  effect(() => {
    const mode = m.mode.get(), url = m.videoUrl.get(), ready = m.videoReady.get(), seeking = m.seeking.get(), predicting = props.predicting;
    if (!pendingFocus) return;
    if (mode !== 'video' || !ready || url !== pendingFocus.url) return cancelPendingFocus();
    const isEnabled = pendingFocus.action === 'detect' ? !seeking && !predicting : !seeking;
    if (!isEnabled) { pendingFocus.sawDisabled = true; return; }
    if (!pendingFocus.sawDisabled) return;
    const { action, url: expectedUrl } = pendingFocus, seq = ++focusSeq;
    pendingFocus = null; detachNavListeners();
    queueMicrotask(() => {
      if (seq !== focusSeq || m.mode.peek() !== 'video' || m.videoUrl.peek() !== expectedUrl) return;
      const active = document.activeElement;
      if (active && active !== document.body) return;
      barEl.peek()?.querySelector<HTMLButtonElement>(`button[data-video-action="${action}"]:not(:disabled)`)?.focus({ preventScroll: true });
    });
  });

  function onVideoKey(e: KeyboardEvent) {
    if (m.mode.peek() !== 'video' || !m.videoReady.peek()) return;
    if ((e.target as HTMLElement | null)?.closest('button, input, select, textarea, a, [role="switch"], [role="slider"]')) return;
    if (e.key === ' ' || e.key === 'k') { e.preventDefault(); m.togglePlay(); }
    else if (e.key === 'ArrowLeft' || e.key === ',') { e.preventDefault(); m.stepFrame(-1); }
    else if (e.key === 'ArrowRight' || e.key === '.') { e.preventDefault(); m.stepFrame(1); }
  }

  function stepFrame(delta: -1 | 1, action: VideoAction, e: MouseEvent) {
    const hadFocus = document.activeElement === e.currentTarget;
    m.stepFrame(delta);
    if (hadFocus && m.seeking.peek()) armPendingFocus(action, true);
  }

  function onDetectClick(e: MouseEvent) {
    if (document.activeElement !== e.currentTarget) return void m.detectCurrentFrame();
    const seq = armPendingFocus('detect', false);
    void m.detectCurrentFrame().then((sent) => {
      if (!sent) { if (pendingFocus && seq === focusSeq) cancelPendingFocus(); return; }
      queueMicrotask(() => { if (pendingFocus && !pendingFocus.sawDisabled && seq === focusSeq && !props.predicting) cancelPendingFocus(); });
    });
  }

  const trackSummary = () => (props.tracking?.enabled.get() ? <TrackSummaryBar tracking={props.tracking} /> : null);

  return (
    <>
      {m.mode.get() === 'video' ? (
        <div class="media-bar" data-media-bar="video" ref={barEl} onkeydown={onVideoKey}>
          <div class="media-row">
            <div class="transport">
              <Button size="sm" variant="secondary" icon={m.playing.get() ? Square : Play} aria-label={m.playing.get() ? 'Pause video' : 'Play video'} disabled={!m.videoReady.get()} onclick={() => m.togglePlay()}>{m.playing.get() ? 'Pause' : 'Play'}</Button>
              <Button size="sm" variant="ghost" icon={ChevronLeft} aria-label="Step back 1 frame" data-video-action="step-back" disabled={!m.videoReady.get() || m.seeking.get()} onclick={(e) => stepFrame(-1, 'step-back', e)}>−1f</Button>
              <Button size="sm" variant="ghost" iconRight={ChevronRight} aria-label="Step forward 1 frame" data-video-action="step-fwd" disabled={!m.videoReady.get() || m.seeking.get()} onclick={(e) => stepFrame(1, 'step-fwd', e)}>+1f</Button>
            </div>
            <span class="readout num">
              {formatMediaTime(m.currentTime.get())} / {formatMediaTime(m.duration.get())}
              {(() => { const step = m.frameStep.get(), total = totalFramesFor(m.duration.get(), step); return total > 0 ? <span class="faint"> · f {frameIndexAt(m.currentTime.get(), step, total)} / {total}</span> : null; })()}
            </span>
            <div class="media-right">
              {m.playing.get() && m.fps.get() > 0 ? <span class="live-stat num">{m.fps.get().toFixed(1)} FPS · {Math.round(m.latencyMs.get())} ms</span> : null}
              <div class="auto-wrap"><Switch label="Auto" bind:checked={m.autoDetect} /></div>
              {props.tracking ? <TrackControl tracking={props.tracking} uid={uid} /> : null}
              <Button size="sm" variant="ghost" icon={Scan} data-video-action="detect" disabled={!m.videoReady.get() || m.seeking.get() || props.predicting} onblur={(e) => { if (pendingFocus?.action === 'detect' && !(e.currentTarget as HTMLButtonElement).disabled) cancelPendingFocus(); }} onclick={onDetectClick}>Detect frame</Button>
              {props.onSendToVideoReview ? <Button size="sm" variant="ghost" icon={ScanSearch} data-video-action="review-frames" disabled={!m.videoReady.get()} onclick={() => props.onSendToVideoReview?.()}>Find review frames</Button> : null}
            </div>
          </div>
          {trackSummary()}
          {m.duration.get() > 0 ? (
            <div class="scrubber">
              <Slider inline label="Timeline" value={m.currentTime.get()} min={0} max={m.duration.get()} step={Math.max(0.001, Math.round(m.frameStep.get() * 10000) / 10000)} format={formatMediaTime} oninput={(v) => m.seekTo(v, false)} />
            </div>
          ) : null}
        </div>
      ) : m.mode.get() === 'webcam' ? (
        <div class="media-bar webcam" data-media-bar="webcam">
          <div class="media-row">
            <span class="cam-state num">
              <span class="dot" class:on={m.camActive.get() && !m.camPaused.get()} class:paused={m.camPaused.get()} aria-hidden="true"></span>
              {m.camStarting.get() ? 'Starting camera…' : m.camErr.get() ? 'Camera unavailable' : m.camPaused.get() ? 'Camera paused' : 'Live webcam'}
            </span>
            {m.camActive.get() && m.fps.get() > 0 ? <span class="live-stat num" data-webcam-fps>{m.fps.get().toFixed(1)} FPS · {Math.round(m.latencyMs.get())} ms</span> : null}
            <div class="media-right">
              {props.tracking ? <TrackControl tracking={props.tracking} uid={uid} /> : null}
              {m.camActive.get() ? <Button size="sm" variant="secondary" icon={m.camPaused.get() ? Play : Square} onclick={() => m.toggleCamPause()}>{m.camPaused.get() ? 'Resume' : 'Pause'}</Button> : null}
              <Button size="sm" variant="destructive" icon={CircleStop} onclick={() => m.stopWebcam()}>Stop camera</Button>
            </div>
          </div>
          {trackSummary()}
        </div>
      ) : null}
    </>
  );
}

css`
  .live-wrap { position: relative; width: 100%; height: 100%; display: grid; place-items: center; background: var(--bg-inset); overflow: hidden; }
  .live-canvas { width: 100%; height: 100%; object-fit: contain; display: block; }
  .live-hud { position: absolute; top: var(--space-3); left: var(--space-3); z-index: 2; display: inline-flex; align-items: center; gap: var(--space-2); padding: 4px var(--space-2); border-radius: var(--radius-sm); background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); border: 1px solid var(--line-default); box-shadow: var(--shadow-sm); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-primary); pointer-events: none; }
  .live-hud .dot, .cam-state .dot { width: 8px; height: 8px; border-radius: var(--radius-full); }
  .live-hud .dot, .cam-state .dot.on { background: var(--danger-solid); }
  .cam-state .dot { background: var(--text-tertiary); }
  .live-hud .dot.paused, .cam-state .dot.paused { background: var(--warning-solid); }
  .badge-label { font-weight: var(--weight-semibold); letter-spacing: 0.04em; }
  .metric, .err-msg { color: var(--text-secondary); }
  .live-status, .live-error { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-2); max-width: 420px; padding: var(--space-6); text-align: center; color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .live-error { color: var(--text-primary); }
  .live-error :global(svg) { color: var(--danger-text); }
  .err-title { font-size: var(--type-base-size); font-weight: var(--weight-medium); }
  .err-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: var(--space-2); margin-top: var(--space-2); }
  .media-bar { display: grid; gap: var(--space-2); padding: var(--space-2) var(--space-3); border-top: 1px solid var(--line-subtle); background: var(--bg-panel); }
  .media-row { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2) var(--space-3); }
  .transport, .media-right, .track-actions { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1); }
  .media-right, .track-actions { margin-left: auto; }
  .media-right { gap: var(--space-2); }
  .readout, .cam-state, .live-stat { display: inline-flex; align-items: center; gap: 6px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); white-space: nowrap; }
  .faint { color: var(--text-tertiary); }
  .auto-wrap { display: inline-flex; align-items: center; gap: 6px; font-size: var(--type-sm-size); color: var(--text-secondary); cursor: pointer; user-select: none; }
  .track-wrap.disabled { cursor: not-allowed; }
  .track-strip { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-2) var(--space-3); padding-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .track-stats { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .track-metric { white-space: nowrap; }
  .track-classes { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 4px; min-width: 0; }
  .track-pill { display: inline-flex; align-items: center; gap: 4px; max-width: 140px; padding: 0 6px; border-radius: var(--radius-xs); border: 1px solid var(--line-subtle); background: var(--bg-app); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); white-space: nowrap; }
  .track-pill b { color: var(--text-primary); font-weight: var(--weight-medium); }
  .scrubber :global(.slider.inline) { grid-template-columns: 64px minmax(0, 1fr) 48px; }
  .scrubber :global(output.val) { font-family: var(--font-sans); font-variant-numeric: tabular-nums; }
  @media (max-width: 767px) { .media-bar { padding: var(--space-2) var(--space-4); } .media-right, .track-actions { margin-left: 0; } }
`;
