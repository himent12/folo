// Shared bench support, dialog form lifecycle, confirm/action guards, live bench shell/loaders, query sync, and interval plot.
import ArrowLeft from '$icons/arrow-left';
import Target from '$icons/target';
import { computed, css, defaults, effect, onCleanup, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { LiveBench } from '$lib/api/liveBench';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import type { BenchEntry, LabelAgent, SystemInfo } from '$lib/api/types';
import { BENCH_FEATURE } from '$lib/bench/rules';
import { metric } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import Button, { type ButtonProps } from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Gate from '$lib/ui/Gate';
import Panel from '$lib/ui/Panel';
import { toast } from '$lib/ui/toast';
import { labelUnavailable } from '../label/Dialogs';
import { isEscapeBlocked, useAnnounce } from '../routeUi';
import type { EntryKind } from './AddEntryDialog';
import { along } from './charts';

export { isEscapeBlocked as isBenchEscapeBlocked, useAnnounce };

/** True when `system` or a 501 error indicates the server lacks vision benchmarks. */
export const cannotBench = (system: SystemInfo | undefined, error?: unknown): boolean =>
  (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, BENCH_FEATURE));
/** True when hub features or server system/error indicate vision benchmarks are unavailable. */
export const benchUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean => hub.lacks(BENCH_FEATURE) || cannotBench(system, error);

/** Empty state shown on benchmark screens when the connected server lacks vision benchmarks. */
export function Unsupported() {
  return (
    <Panel pad="none">
      <EmptyState
        icon={Target} title="This server has no vision benchmarks"
        description="Benchmarks need a current `folo serve` started without `--mock`: it keeps their images, runs the entries and scores them."
        actions={() => <Button icon={ArrowLeft} href={href('/models')}>All models</Button>}
      />
    </Panel>
  );
}

/** True when `t` parses as an integer in `[lo, hi]`. */
export const wholeInRange = (t: string, lo: number, hi: number): boolean => {
  const n = Number(t);
  return t.trim() !== '' && Number.isInteger(n) && n >= lo && n <= hi;
};

/** Gate reason while coding agents are loading or none are installed on the server. */
export const agentMissingWhy = (agent: LabelAgent | undefined, agents: readonly LabelAgent[] | undefined): string | null =>
  agent ? null : agents ? 'Install Claude Code, Codex or Antigravity on the server’s machine' : 'Checking which agents are installed';

/** Formats 0..1 chart ticks cleanly as `0`, `1`, or two decimals. */
export const unitTick = (v: number) => (v === 0 || v === 1 ? String(v) : v.toFixed(2));

/** Managed submit/touched/error/busy state with stale-response and unmount guards. */
export function useDialogForm() {
  const busy = signal(false), error = signal<unknown>(undefined), touched = signal(false);
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  const reset = () => { seq++; busy.set(false); error.set(undefined); touched.set(false); };
  const show = (e: string | null) => (touched.get() ? e : null);
  const showNow = (text: string, e: string | null) => (touched.get() || text.trim() ? e : null);
  async function run<T>(task: () => Promise<T>, opts?: { onSuccess?: (result: T, current: boolean) => void; onError?: (err: unknown) => void; guard?: () => boolean }): Promise<void> {
    const mySeq = ++seq, epoch = hub.epoch;
    busy.set(true);
    try {
      const res = await task();
      if (hub.epoch !== epoch || opts?.guard?.() === false) return;
      opts?.onSuccess?.(res, alive && mySeq === seq);
    } catch (err) {
      if (!alive || mySeq !== seq || hub.epoch !== epoch || opts?.guard?.() === false) return;
      if (opts?.onError) opts.onError(err);
      else error.set(err);
    } finally {
      if (alive && mySeq === seq) busy.set(false);
    }
  }
  return { busy, error, touched, show, showNow, reset, isAlive: () => alive, run };
}

/** Guarded confirmation action state (`open`/`busy`/`status`) with stale-epoch, context-change, and unmount safety. */
export function useConfirmAction<T = boolean>(initial: T, contextKey: () => string) {
  const open = signal<T>(initial), busy = signal(false), status = new DialogStatus();
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  const reset = () => { seq++; open.set(initial); busy.set(false); status.clear(); };
  async function run(opts: { errTitle: string; checkPath?: boolean; isOpen: () => boolean; task: (epoch: number) => Promise<void | ((same: boolean, startPath: string) => void)> }) {
    if (busy.peek() || (opts.checkPath && router.location.path !== router.route.path)) return;
    const epoch = hub.epoch, my = ++seq, startPath = router.location.path, startCtx = contextKey();
    const isSame = () => alive && contextKey() === startCtx && hub.epoch === epoch && hub.mode !== 'connecting';
    busy.set(true);
    try {
      const after = await opts.task(epoch);
      if (hub.epoch === epoch && hub.mode !== 'connecting') after?.(isSame(), startPath);
    } catch (err) {
      if (isSame() && opts.isOpen()) status.error(err, opts.errTitle);
      // page-level: confirm dialog is already closed, unmounted, or on another item.
      else if (hub.epoch === epoch && hub.mode !== 'connecting') toast.error(err, opts.errTitle);
    } finally {
      if (my === seq) busy.set(false);
    }
  }
  return { open, busy, status, reset, run, isAlive: () => alive };
}

/** Shared live benchmark connection + feature-gated resource factory for Bench detail/compare/entry/loop routes. */
export function useBenchLive(benchId: () => string) {
  const system = new Resource((s) => hub.api.system(s));
  const noBench = computed(() => benchUnavailable(system.data));
  const noLabel = computed(() => labelUnavailable(system.data));
  const live = new LiveBench(() => (noBench.get() ? null : benchId() || null));
  // Running the same checkpoint twice can produce two entries with the same name and score.
  const repeated = computed(() => {
    const seen = new Set<string>(), duplicates = new Set<string>();
    for (const e of live.entries) {
      if (seen.has(e.name)) duplicates.add(e.name);
      seen.add(e.name);
    }
    return duplicates;
  });
  const entryLabel = (e: BenchEntry | null) => !e ? 'the entry' : repeated.get().has(e.name) ? `${e.name} · ${e.id}` : e.name;
  const unsupported = computed(() => benchUnavailable(system.data, live.error));
  const whenBench = <T,>(fn: (s: AbortSignal) => Promise<T>, opts?: { labelOnly?: boolean; empty?: T; startFrom?: () => Resource<T> | null | undefined }): Resource<T> =>
    new Resource<T>((s) => (noBench.get() ? Promise.resolve(opts?.empty as T) : opts?.labelOnly && noLabel.get() ? Promise.resolve([] as unknown as T) : fn(s)), opts?.startFrom ? { startFrom: opts.startFrom } : undefined);
  return { system, noBench, noLabel, live, entryLabel, unsupported, whenBench };
}

/** Syncs a benchmark page's Add Entry dialog open/kind state with `?add=model|agent|external`. */
export function useAddQuery(clearAdd: () => void, canClose: () => boolean = () => true) {
  const parseKind = (p: string | null): EntryKind => (p === 'agent' || p === 'external' ? p : 'model');
  const addParam = computed(() => (router.route.name === 'benchmark' ? router.route.query.get('add') : null));
  const first = untrack(() => addParam.get());
  const addOpen = signal(first !== null), addKind = signal<EntryKind>(parseKind(first));
  let openedFromUrl = first !== null;
  function openAdd(kind: EntryKind = 'model', fromUrl = false) { openedFromUrl = fromUrl; addKind.set(kind); addOpen.set(true); }
  effect(() => {
    const p = addParam.get();
    if (p !== null) untrack(() => openAdd(parseKind(p), true));
    else if (openedFromUrl && untrack(() => addOpen.get()) && untrack(canClose)) { openedFromUrl = false; untrack(() => addOpen.set(false)); }
  });
  effect(() => {
    if (addOpen.get()) return;
    openedFromUrl = false;
    const r = untrack(() => router.route), loc = untrack(() => router.location);
    if (r.name === 'benchmark' && loc.name === 'benchmark' && r.query.has('add')) untrack(clearAdd);
  });
  return { addOpen, addKind, openAdd };
}

/** Shared outer shell for Benchmark, BenchEntry, BenchLoop, and BenchCompare: unsupported, 404/error, loading skeleton, or ready view. */
export function BenchPageShell(props: {
  unsupported: boolean; live: LiveBench; title: string; errorTitle: string; loadingLabel: string;
  skeleton: () => JSX.Element; children: () => JSX.Element;
}) {
  return (
    <>
      {props.unsupported ? <Page title="Benchmarks"><Unsupported /></Page>
        : props.live.error && !props.live.bench ? (
          <Page title={props.title} actions={() => <Button icon={ArrowLeft} href={href('/benchmarks')}>All benchmarks</Button>}>
            {props.live.error instanceof ApiError && props.live.error.status === 404
              ? <ErrorState error={props.live.error} title="Benchmark not found" />
              : <ErrorState error={props.live.error} title={props.errorTitle} retry={() => props.live.retry()} />}
          </Page>
        ) : !props.live.bench || props.live.loading ? (
          <div class="sk-page" aria-busy="true" aria-label={props.loadingLabel}>{props.skeleton()}</div>
        ) : props.children()}
    </>
  );
}

/** Standard dialog footer with optional status/gate message, Cancel button, and gated primary submit button. */
export function DialogFooter(props: {
  why?: string | null; reason: string | null; busy?: boolean; cancelDisabled?: boolean; onCancel: () => void;
  form?: string; onSubmit?: () => void; icon?: ButtonProps['icon']; submitLabel: string; left?: () => unknown;
}) {
  return (
    <>
      {props.left ? props.left() : props.why ? <p class="why" data-gate-why>{props.why}</p> : null}
      <Button variant="ghost" disabled={props.cancelDisabled} onclick={props.onCancel}>Cancel</Button>
      <Gate reason={props.reason}>
        {(why) => (
          <Button variant="primary" type={props.form ? 'submit' : 'button'} form={props.form} icon={props.icon} loading={props.busy} disabled={!!why()} aria-describedby={why()} onclick={props.onSubmit}>
            {props.submitLabel}
          </Button>
        )}
      </Gate>
    </>
  );
}

/** Destructive confirmation dialog with optional gate reason and busy-close guard. */
export function ConfirmDialog(props: {
  open: boolean; busy: boolean; title: string; description: string; status: DialogStatus; cancelLabel?: string;
  confirmLabel: string; icon?: ButtonProps['icon']; reason?: string | null; onClose: () => void; onConfirm: () => void;
}) {
  return (
    <Dialog
      open={props.open} onclose={props.onClose} onbeforeclose={() => !props.busy} title={props.title}
      description={props.description} size="sm" status={props.status}
      footer={() => (
        <>
          {props.reason ? <p class="why" data-gate-why>{props.reason}</p> : null}
          <Button disabled={props.busy} onclick={() => !props.busy && props.onClose()}>{props.cancelLabel ?? 'Cancel'}</Button>
          {props.reason !== undefined ? (
            <Gate reason={props.reason}>
              {(why) => <Button variant="destructive" icon={props.icon} loading={props.busy} disabled={!!why()} aria-describedby={why()} onclick={props.onConfirm}>{props.confirmLabel}</Button>}
            </Gate>
          ) : (
            <Button variant="destructive" icon={props.icon} loading={props.busy} onclick={props.onConfirm}>{props.confirmLabel}</Button>
          )}
        </>
      )}
    />
  );
}

/** Dot-and-whisker 95% confidence interval plot on a shared domain scale, with optional leader band. */
export function IntervalPlot(props: {
  value: number; ci: readonly [number, number]; domain: readonly [number, number];
  band?: readonly [number, number] | null; height?: number; label?: string; below?: boolean; color?: string | null;
}) {
  const p = defaults(props, { band: null, height: 20, label: 'mAP50-95', below: false, color: null });
  const pct = (v: number) => `${(along(p.domain, v) * 100).toFixed(2)}%`;
  return (
    <svg class="iv-plot-svg" height={p.height} style={{ '--ink': p.color ?? undefined }} role="img" aria-label={`${p.label} ${metric(p.value)}, 95% interval ${metric(p.ci[0])} to ${metric(p.ci[1])}`}>
      {p.band ? <rect class="band" x={pct(p.band[0])} width={`${((along(p.domain, p.band[1]) - along(p.domain, p.band[0])) * 100).toFixed(2)}%`} y="0" height="100%" /> : null}
      <g class="marks">
        <line class="axis" x1="0" x2="100%" y1="0" y2="0" />
        {p.below ? <path class="off" d="M0 0 l7 -4.5 v9 z" /> : (
          <>
            <line class="whisker" x1={pct(p.ci[0])} x2={pct(p.ci[1])} y1="0" y2="0" />
            <line class="cap" x1={pct(p.ci[0])} x2={pct(p.ci[0])} y1="-4" y2="4" />
            <line class="cap" x1={pct(p.ci[1])} x2={pct(p.ci[1])} y1="-4" y2="4" />
            <circle class="dot" cx={pct(p.value)} cy="0" r="3.5" />
          </>
        )}
      </g>
    </svg>
  );
}

css`
  .why { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .sk-page { max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6); display: grid; gap: var(--space-5); }
  .iv-plot-svg { display: block; width: 100%; overflow: visible; }
  .iv-plot-svg .band { fill: var(--bg-active); }
  .iv-plot-svg .marks { transform: translateY(50%); }
  .iv-plot-svg .axis { stroke: var(--chart-grid); stroke-width: 1; }
  .iv-plot-svg .whisker, .iv-plot-svg .cap { stroke: var(--ink, var(--text-tertiary)); stroke-width: 1.5; stroke-linecap: round; }
  .iv-plot-svg .dot { fill: var(--ink, var(--text-primary)); stroke: var(--bg-panel); stroke-width: 1.5; }
  .iv-plot-svg .off { fill: var(--text-tertiary); }
  @media (max-width: 767px) { .why { flex-basis: 100%; } .sk-page { padding: var(--space-4); } }
`;
