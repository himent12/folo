// Run outcome banner under the header: OOM fixes, failure summaries, stopped/interrupted, queued wait, and schedule warnings.
import Box from '$icons/box';
import CircleCheck from '$icons/circle-check';
import CircleStop from '$icons/circle-stop';
import Clock from '$icons/clock';
import Database from '$icons/database';
import Play from '$icons/play';
import RotateCcw from '$icons/rotate-ccw';
import ScanSearch from '$icons/scan-search';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, effect, For, signal } from 'fw';
import { hub } from '$lib/api/index';
import { stoppedEarly } from '$lib/api/progress';
import type { Run, SystemInfo } from '$lib/api/types';
import { bytes, duration, score } from '$lib/format';
import { fitFixes, isOom, oomCalibration, oomDetail, oomFixes, retryPath, vramForecaster, type OomFix } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import type { IconType } from '$lib/ui/types';
import Callout from './Callout';
import { failedEpoch, failedTitle, failureSummary } from './readings';
import { LEARNED_MAP, plain, scheduleTitle, shortCause, suggestedEpochs } from './warnings';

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

export default function Outcome(props: OutcomeProps) {
  const warnings = () => props.warnings ?? NONE;
  const oom = computed(() => props.run.status === 'failed' && isOom(props.run.error));
  const fixes = signal<OomFix[] | null>(null);
  const gpuBytes = computed(() => {
    const d = props.run.config.device;
    const g = props.system?.gpus.find((x) => (d.startsWith('gpu:') ? `gpu:${x.ordinal}` === d : true));
    return g && g.memory_bytes > 0 ? g.memory_bytes : null;
  });

  effect(() => {
    const system = props.system;
    if (!oom.get() || !system) {
      fixes.set(!oom.get() ? [] : system === null ? oomFixes(props.run.config) : null);
      return;
    }
    const ctrl = new AbortController();
    const c = props.run.config;
    const gb = gpuBytes.get();
    fitFixes(c, gb, vramForecaster(hub.api, system, ctrl.signal), oomCalibration(c, gb)).then(
      (f) => !ctrl.signal.aborted && fixes.set(f),
      () => {},
    );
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
      <Button size="sm" icon={RotateCcw} href={href(`${retryPath(props.run.id)}&epochs=${suggested.get()}`)}>
        Train {suggested.get()} epochs
      </Button>
    ) : (
      <Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button>
    );

  const why = () => (
    <For each={warnings()} key={(w) => w}>
      {(w) => <p class="why">{plain(w(), learned.get())}</p>}
    </For>
  );

  const bestFact = () => (
    <span>
      {props.run.best && props.run.best.map50_95 > 0 ? (
        <>best mAP50-95 <span class="num">{score(props.run.best.map50_95)}</span> at epoch {props.run.best.epoch}</>
      ) : (
        'no detections'
      )}
    </span>
  );

  const earlyFact = () =>
    stoppedEarly(props.run) ? (
      <span>
        stopped early at epoch {props.run.epoch} of {props.run.epochs}
        {props.run.best ? `: no better score after epoch ${props.run.best.epoch}` : ''}
      </span>
    ) : null;

  const handOff = () =>
    props.run.model_id ? (
      <>
        <Button size="sm" icon={Box} href={href(`/models/${props.run.model_id}`)}>Open model</Button>
        {props.run.best?.map50_95 !== 0 ? (
          <Button size="sm" icon={ScanSearch} href={href(`/playground?model=${props.run.model_id}`)}>Try in Playground</Button>
        ) : null}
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
          tone="danger"
          icon={TriangleAlert}
          title="Ran out of GPU memory"
          role="alert"
          stack
          moreLabel="More fixes"
          also={short.get()}
          actions={() =>
            fixes.get() === null ? (
              <Button size="sm" variant="primary" icon={RotateCcw} loading>Retry with smaller settings</Button>
            ) : fixes.get()![0] ? (
              <Button size="sm" variant="primary" icon={RotateCcw} href={href(retryPath(props.run.id, fixes.get()![0]))}>
                {fixLabel(fixes.get()![0]!)}
              </Button>
            ) : (
              <Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button>
            )
          }
          more={() => (
            <>
              {others.get().length > 0 || short.get() ? (
                <div class="alts cta-row">
                  <For each={others.get()} key={(f) => f.kind}>
                    {(f) => <Button size="sm" href={href(retryPath(props.run.id, f()))}>{fixLabel(f())}</Button>}
                  </For>
                  {short.get() ? scheduleFix() : null}
                </div>
              ) : null}
              {driver.get() ? (
                <>
                  <p class="d-head">Driver report</p>
                  <code class="mono">{driver.get()}</code>
                </>
              ) : null}
              {short.get() ? why() : null}
            </>
          )}
        >
          Batch {props.run.config.batch} at {props.run.config.imgsz} px with <Ident value={props.run.config.arch} /> did not fit{failedEpoch(props.run) === null ? ' before its first step' : `, at epoch ${failedEpoch(props.run)}`}.
        </Callout>
      ) : status() === 'failed' ? (
        <Callout
          tone="danger"
          icon={TriangleAlert}
          title={failedTitle(props.run)}
          role="alert"
          moreLabel="Details"
          also={short.get()}
          actions={() => (
            <>
              {props.run.error_code === 'data_error' && !props.datasetRemoved ? (
                <Button size="sm" icon={Database} href={href(`/datasets/${props.run.config.dataset_id}`)}>Check dataset</Button>
              ) : null}
              {resumeAction()}
            </>
          )}
          more={() => (
            <>
              {summary.get() && props.run.error ? (
                <>
                  <p class="d-head first">Error message</p>
                  <code class="mono raw">{props.run.error}</code>
                </>
              ) : null}
              <div class="alts cta-row">
                <Button size="sm" icon={RotateCcw} href={href(retryPath(props.run.id))}>New run like this</Button>
              </div>
              {short.get() ? (
                <>
                  <p class="d-head">{short.get()!.title.replace(/:$/, '')}</p>
                  {why()}
                  <div class="alts cta-row">{scheduleFix()}</div>
                </>
              ) : null}
            </>
          )}
        >
          {summary.get() ?? props.run.error}
        </Callout>
      ) : status() === 'completed' && short.get() ? (
        <Callout
          tone="success"
          icon={CircleCheck}
          title={`Completed in ${duration(props.elapsed)}`}
          moreLabel="Why?"
          also={short.get()}
          facts={() => (
            <>
              {bestFact()}
              {earlyFact()}
            </>
          )}
          actions={scheduleFix}
          more={why}
        />
      ) : status() === 'stopped' ? (
        <Callout
          tone="neutral"
          icon={CircleStop}
          title={stoppedTitle(props.run)}
          moreLabel="Why?"
          also={short.get()}
          more={short.get() ? why : undefined}
          actions={() => (
            <>
              {short.get() ? scheduleFix() : null}
              {resumeAction()}
              {handOff()}
            </>
          )}
        >
          {canContinue(props.run)
            ? `The last checkpoint was kept${props.run.model_id ? ' and saved as a model' : ''}.`
            : props.run.started
              ? 'No epoch had finished, so nothing was saved.'
              : 'It never trained, so nothing was saved.'}
        </Callout>
      ) : status() === 'queued' && props.waiting ? (
        <Callout tone="neutral" icon={props.waitingIcon ?? Clock} title={props.waitingTitle ?? 'Waiting to start'} actions={props.waitingActions}>
          {props.waiting}
        </Callout>
      ) : short.get() ? (
        <Callout tone="warning" icon={TriangleAlert} title={short.get()!.title} role="note" label="Schedule warning" moreLabel="Why?" runIn more={why} actions={scheduleFix}>
          {short.get()!.msg}
        </Callout>
      ) : null}
    </>
  );
}

css`
  .alts { display: flex; flex-wrap: wrap; gap: var(--space-2); padding-top: var(--space-1); }
  .d-head { margin-top: var(--space-2); color: var(--text-tertiary); }
  .d-head.first { margin-top: 0; }
  code { display: block; overflow-wrap: anywhere; color: var(--text-secondary); }
  .raw {
    margin-top: var(--space-1);
    padding: var(--space-2) var(--space-3);
    background: var(--bg-inset);
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-sm);
  }
  .why { max-inline-size: var(--measure); }
  .why + .why { margin-top: var(--space-2); }
  @media (max-width: 767px) {
    .alts { flex-direction: column; align-items: stretch; }
    .alts > :global(.btn.btn) { min-width: 0; }
  }
`;
