// Status/outcome callout banner (`Callout`) and Run detail `Outcome` banner (OOM fixes, failures, stopped/queued, schedule warnings).
import Box from '$icons/box';
import CircleCheck from '$icons/circle-check';
import CircleStop from '$icons/circle-stop';
import Clock from '$icons/clock';
import Database from '$icons/database';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import ScanSearch from '$icons/scan-search';
import TriangleAlert from '$icons/triangle-alert';
import { computed, createUniqueId, css, Dynamic, effect, For, signal } from 'fw';
import { hub } from '$lib/api/index';
import { stoppedEarly } from '$lib/api/progress';
import type { Run, SystemInfo } from '$lib/api/types';
import { bytes, duration, score } from '$lib/format';
import { fitFixes, isOom, oomCalibration, oomDetail, oomFixes, retryPath, vramForecaster, type OomFix } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import Meta from '$lib/ui/Meta';
import type { IconType } from '$lib/ui/types';
import { failedEpoch, failedTitle, failureSummary } from './readings';
import { LEARNED_MAP, plain, scheduleTitle, shortCause, suggestedEpochs } from './warnings';

type Tone = 'success' | 'warning' | 'danger' | 'neutral';

export interface CalloutProps {
  tone: Tone;
  icon: IconType;
  title: string;
  role?: 'status' | 'alert' | 'note';
  label?: string;
  stack?: boolean;
  brief?: boolean;
  runIn?: boolean;
  children?: JSX.Element;
  facts?: JSX.Element;
  actions?: JSX.Element;
  more?: JSX.Element;
  moreLabel?: string;
  also?: { icon: IconType; tone: Tone; title: string; msg?: string };
}

export default function Callout(props: CalloutProps) {
  const uid = createUniqueId();
  const open = signal(false);

  return (
    <div
      class={`callout ${props.tone}`}
      class:stack={props.stack ?? false}
      class:brief={props.brief ?? false}
      class:run-in={props.runIn ?? false}
      class:two={!!props.also}
      role={props.role ?? 'status'}
      aria-label={props.label}
    >
      <Dynamic component={props.icon} size={16} aria-hidden="true" />
      {props.facts ? (
        <p class="c-text facts">
          <Meta>
            <span class="c-title">{props.title}</span>
            {props.facts}
          </Meta>
        </p>
      ) : (
        <p class="c-text">
          <span class="c-title">{props.title}</span>
          {props.children ? <span class="c-msg">{props.children}</span> : null}
        </p>
      )}
      {props.also ? (
        <>
          <span class={`c-also-mark ${props.also.tone}`} aria-hidden="true"><Dynamic component={props.also.icon} size={16} /></span>
          <p class={`c-text c-also ${props.also.tone}`}>
            <span class="c-title">{props.also.title}</span>
            {props.also.msg ? <span class="c-msg">{props.also.msg}</span> : null}
          </p>
        </>
      ) : null}
      {props.actions || props.more ? (
        <div class="c-acts cta-row cta-stack">
          {props.actions}
          {props.more ? (
            <button type="button" class="c-more" aria-expanded={open.get()} aria-controls={`${uid}-more`} onclick={() => open.set(!open.peek())}>
              {props.moreLabel ?? 'Details'}
            </button>
          ) : null}
        </div>
      ) : null}
      {props.more ? <div class="c-detail" id={`${uid}-more`} hidden={!open.get()}>{props.more}</div> : null}
    </div>
  );
}

export interface OutcomeProps {
  run: Run;
  elapsed: number | null;
  resuming?: boolean;
  onresume: () => void;
  waiting?: () => JSX.Element;
  waitingTitle?: string;
  waitingIcon?: IconType;
  waitingActions?: () => JSX.Element;
  warnings?: string[];
  datasetName?: string;
  datasetRemoved?: boolean;
  system?: SystemInfo | null;
}

const NONE: string[] = [];

/** Whether `run` has a saved checkpoint to continue from (model or best epoch). */
export const canContinue = (run: Pick<Run, 'best' | 'model_id'>) => !!run.model_id || !!run.best;

/** Whether Resume / Start again is available (disabled on mock server and in-browser demo). */
export const canResume = () => hub.serverMock !== true && hub.mode !== 'mock';

function stoppedTitle(run: Run) {
  const who = run.cloud ? 'the worker' : 'the server';
  if (run.error_code === 'interrupted') return run.started ? `Interrupted: ${who} stopped during training` : `Interrupted: ${who} stopped before it started`;
  return canContinue(run) ? `Stopped at epoch ${run.epoch}` : run.started ? 'Stopped during its first epoch' : 'Stopped before it started';
}

/** Run outcome banner under the header: OOM fixes, failure summaries, stopped/interrupted, queued wait, and schedule warnings. */
export function Outcome(props: OutcomeProps) {
  const warnings = () => props.warnings ?? NONE;
  const oom = computed(() => props.run.status === 'failed' && isOom(props.run.error, props.run.error_code));
  const fixes = signal<OomFix[] | null>(null);
  const gpuBytes = computed(() => {
    const d = props.run.config.device;
    const g = props.system?.gpus.find((x) => (d.startsWith('gpu:') ? `gpu:${x.ordinal}` === d : true));
    return g && g.memory_bytes > 0 ? g.memory_bytes : null;
  });

  effect(() => {
    const system = props.system;
    if (!oom.get() || !system) return fixes.set(!oom.get() ? [] : system === null ? oomFixes(props.run.config) : null);
    const ctrl = new AbortController(), c = props.run.config, gb = gpuBytes.get();
    fitFixes(c, gb, vramForecaster(hub.api, system, ctrl.signal), oomCalibration(c, gb)).then((f) => !ctrl.signal.aborted && fixes.set(f), () => {});
    return () => ctrl.abort();
  });

  const fixLabel = (f: OomFix) => (f.vram !== undefined ? `${f.label} · ~${bytes(f.vram, prefs.units)}` : f.label);
  const driver = computed(() => (oom.get() ? oomDetail(props.run.error) : null));
  const suggested = computed(() => suggestedEpochs(warnings(), props.run.config.epochs));
  const learned = computed(() => (props.run.best?.map50_95 ?? 0) >= LEARNED_MAP);
  const short = computed(() => {
    const w = warnings();
    return w.length ? { icon: TriangleAlert, tone: 'warning' as const, title: scheduleTitle(w, learned.get()), msg: shortCause(w) } : undefined;
  });
  const others = computed(() => fixes.get()?.slice(1).filter((f) => f.fits !== false) ?? []);
  const summary = computed(() => (props.run.status === 'failed' ? failureSummary(props.run.error_code, props.datasetName ?? 'this run', failedEpoch(props.run) !== null) : null));
  const status = () => props.run.status;

  const scheduleFix = () =>
    suggested.get() && suggested.get()! > props.run.config.epochs ? (
      <Button size="sm" icon={RotateCcw} href={href(`${retryPath(props.run.id)}&epochs=${suggested.get()}`)}>Train {suggested.get()} epochs</Button>
    ) : (
      <Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button>
    );
  const why = () => <For each={warnings()} key={(w) => w}>{(w) => <p class="why">{plain(w(), learned.get())}</p>}</For>;
  const bestFact = () => (
    <span>
      {props.run.best && props.run.best.map50_95 > 0 ? <>best mAP50-95 <span class="num">{score(props.run.best.map50_95)}</span> at epoch {props.run.best.epoch}</> : 'no detections'}
    </span>
  );
  const earlyFact = () =>
    stoppedEarly(props.run) ? (
      <span>stopped early at epoch {props.run.epoch} of {props.run.epochs}{props.run.best ? `: no better score after epoch ${props.run.best.epoch}` : ''}</span>
    ) : null;
  const handOff = () =>
    props.run.model_id ? (
      <>
        <Button size="sm" icon={Box} href={href(`/models/${props.run.model_id}`)}>Open model</Button>
        {props.run.best?.map50_95 !== 0 ? <Button size="sm" icon={ScanSearch} href={href(`/playground?model=${props.run.model_id}`)}>Try in Playground</Button> : null}
      </>
    ) : null;
  const resumeAction = () =>
    canResume() ? (
      <Button size="sm" icon={canContinue(props.run) ? Play : RotateCcw} loading={props.resuming ?? false} onclick={props.onresume}>
        {canContinue(props.run) ? 'Resume' : 'Start again'}
      </Button>
    ) : null;

  return (
    <>
      {status() === 'failed' && oom.get() ? (
        <Callout
          tone="danger" icon={TriangleAlert} title="Ran out of GPU memory" role="alert" stack moreLabel="More fixes" also={short.get()}
          actions={() =>
            fixes.get() === null ? (
              <Button size="sm" variant="primary" icon={RotateCcw} loading>Review with smaller settings</Button>
            ) : fixes.get()![0] ? (
              <Button size="sm" variant="primary" icon={RotateCcw} href={href(retryPath(props.run.id, fixes.get()![0]))}>{fixLabel(fixes.get()![0]!)}</Button>
            ) : (
              <Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button>
            )
          }
          more={() => (
            <>
              {others.get().length > 0 || short.get() ? (
                <div class="alts cta-row">
                  <For each={others.get()} key={(f) => f.kind}>{(f) => <Button size="sm" href={href(retryPath(props.run.id, f()))}>{fixLabel(f())}</Button>}</For>
                  {short.get() ? scheduleFix() : null}
                </div>
              ) : null}
              {driver.get() ? <><p class="d-head">Driver report</p><code class="mono">{driver.get()}</code></> : null}
              {short.get() ? why() : null}
            </>
          )}
        >
          Batch {props.run.config.batch} at {props.run.config.imgsz} px with <Ident value={props.run.config.arch} /> did not fit{failedEpoch(props.run) === null ? ' before its first step' : `, at epoch ${failedEpoch(props.run)}`}.
        </Callout>
      ) : status() === 'failed' ? (
        <Callout
          tone="danger" icon={TriangleAlert} title={failedTitle(props.run)} role="alert" moreLabel="Details" also={short.get()}
          actions={() => (
            <>
              {props.run.error_code === 'data_error' && !props.datasetRemoved ? <Button size="sm" icon={Database} href={href(`/datasets/${props.run.config.dataset_id}`)}>Check dataset</Button> : null}
              {resumeAction()}
            </>
          )}
          more={() => (
            <>
              {summary.get() && props.run.error ? <><p class="d-head first">Error message</p><code class="mono raw">{props.run.error}</code></> : null}
              <div class="alts cta-row"><Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button></div>
              {short.get() ? <><p class="d-head">{short.get()!.title.replace(/:$/, '')}</p>{why()}<div class="alts cta-row">{scheduleFix()}</div></> : null}
            </>
          )}
        >
          {summary.get() ?? props.run.error}
        </Callout>
      ) : status() === 'completed' && short.get() ? (
        <Callout tone="success" icon={CircleCheck} title={`Completed in ${duration(props.elapsed)}`} moreLabel="Why?" also={short.get()} facts={() => <>{bestFact()}{earlyFact()}</>} actions={scheduleFix} more={why} />
      ) : status() === 'stopped' ? (
        <Callout
          tone="neutral" icon={CircleStop} title={stoppedTitle(props.run)} moreLabel="Why?" also={short.get()} more={short.get() ? why : undefined}
          actions={() => <>{short.get() ? scheduleFix() : null}{resumeAction()}{handOff()}</>}
        >
          {canContinue(props.run) ? `The last checkpoint was kept${props.run.model_id ? ' and saved as a model' : ''}.` : props.run.started ? 'No epoch had finished, so nothing was saved.' : 'It never trained, so nothing was saved.'}
        </Callout>
      ) : status() === 'queued' && props.waiting ? (
        <Callout tone="neutral" icon={props.waitingIcon ?? Clock} title={props.waitingTitle ?? 'Waiting to start'} actions={props.waitingActions}>{props.waiting}</Callout>
      ) : short.get() ? (
        <Callout tone="warning" icon={TriangleAlert} title={short.get()!.title} role="note" label="Schedule warning" moreLabel="Why?" runIn more={why} actions={scheduleFix}>{short.get()!.msg}</Callout>
      ) : null}
    </>
  );
}

css`
  .callout { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: var(--space-2) var(--space-3); min-height: 44px; padding: var(--space-2) var(--space-2) var(--space-2) var(--space-4); background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .callout > :global(svg) { flex-shrink: 0; }
  .c-also-mark { display: inline-flex; color: var(--text-tertiary); }
  .neutral > :global(svg) { color: var(--text-tertiary); }
  .danger > :global(svg), .c-also-mark.danger { color: var(--danger-text); }
  .warning > :global(svg), .c-also-mark.warning { color: var(--warning-text); }
  .success > :global(svg), .c-also-mark.success { color: var(--success-text); }
  .callout.danger { border-left-color: var(--danger-solid); box-shadow: inset 1px 0 0 var(--danger-solid); }
  .callout.warning { border-left-color: var(--warning-solid); box-shadow: inset 1px 0 0 var(--warning-solid); }
  .two .c-acts { grid-column: 3; grid-row: 1 / span 2; }
  .two .c-detail { grid-row: 3; }
  .c-text { min-width: 0; color: var(--text-secondary); text-wrap: pretty; }
  .c-title { margin-right: var(--space-2); font-weight: var(--weight-medium); color: var(--text-primary); }
  .c-msg :global(.num), .facts :global(.num) { color: var(--text-primary); }
  .facts .c-title { margin-right: 0; }
  .c-acts { display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); }
  .c-acts:not(:has(*)) { display: none; }
  .c-more { display: inline-flex; align-items: center; gap: var(--space-1); height: var(--control-md); padding: 0 var(--space-2); border-radius: var(--radius-md); font-size: var(--type-sm-size); color: var(--text-secondary); white-space: nowrap; }
  .c-more::before { content: ''; width: 5px; height: 5px; margin: 0 4px 2px 2px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(45deg); transition: transform var(--dur-fast) var(--ease-standard); }
  .c-more[aria-expanded='true']::before { margin-bottom: -2px; transform: rotate(-135deg); }
  @media (hover: hover) { .c-more:hover { background: var(--bg-hover); color: var(--text-primary); } }
  .c-detail { grid-column: 2 / -1; min-width: 0; padding-bottom: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .c-detail[hidden] { display: none; }
  .c-detail :global(p:not(.d-head)) { max-inline-size: var(--measure); }
  .alts { display: flex; flex-wrap: wrap; gap: var(--space-2); padding-top: var(--space-1); }
  .d-head { margin-top: var(--space-2); color: var(--text-tertiary); }
  .d-head.first { margin-top: 0; }
  code { display: block; overflow-wrap: anywhere; color: var(--text-secondary); }
  .raw { margin-top: var(--space-1); padding: var(--space-2) var(--space-3); background: var(--bg-inset); border: 1px solid var(--line-panel); border-radius: var(--radius-sm); }
  .why { max-inline-size: var(--measure); }
  .why + .why { margin-top: var(--space-2); }
  @media (pointer: coarse) { .c-more { min-height: 44px; } }
  @media (max-width: 1023px) {
    .callout { grid-template-columns: auto minmax(0, 1fr); align-items: start; }
    .callout > :global(svg), .c-also-mark { margin-top: 2px; }
    .c-acts { margin-top: var(--space-1); grid-column: 2; justify-content: flex-start; flex-wrap: wrap; }
    .c-detail, .two .c-acts, .two .c-detail { grid-column: 2; grid-row: auto; }
  }
  @media (max-width: 767px) {
    .callout { padding: var(--space-3); }
    .c-msg { display: block; margin-top: 2px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
    .run-in .c-msg { display: inline; font-size: inherit; line-height: inherit; }
    .c-acts:has(> :global(.btn)), .stack .c-detail { grid-column: 1 / -1; }
    .two .c-acts { grid-column: 2; }
    .c-acts.cta-stack > :global(.btn.btn), .alts > :global(.btn.btn) {
      min-width: 0;
      height: auto;
      min-height: 44px;
      padding: var(--space-2) var(--space-3);
      white-space: normal;
      font-size: var(--type-md-size);
      line-height: var(--type-md-line);
      text-align: center;
    }
    .brief .c-msg, .brief .facts :global(.ui-meta > :not(:first-child)) { display: none; }
    .alts { flex-direction: column; align-items: stretch; }
  }
`;
