// Reactive queue position, wait-time estimation, shared queue actions/copy, and optimistic queue moves for Run and Runs.
import ArrowDown from '$icons/arrow-down';
import ArrowUp from '$icons/arrow-up';
import ChevronsUp from '$icons/chevrons-up';
import X from '$icons/x';
import { computed, onCleanup, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { LiveRun } from '$lib/api/live';
import { settledEta } from '$lib/api/progress';
import { hasFeature, withQueueMove } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { QueueRequest, Run, SystemInfo } from '$lib/api/types';
import { withoutInexactSeed } from '$lib/seed';
import { timeRange } from '$lib/throughput';
import type { MenuItem } from '$lib/ui/Menu';
import { toast } from '$lib/ui/toast';

export type Length = { lo: number; hi: number } | null;
export const REMOVE_LABEL = 'Remove from queue';
export const startLabel = (training: Pick<Run, 'name'> | null | undefined) => (training ? 'Start next' : 'Start now');
export const startHint = (training: Pick<Run, 'name'> | null | undefined) =>
  training ? `Moves it to the front. It starts when ${training.name} finishes: FOLO never interrupts a run.` : 'Starts it now: nothing else is training.';
export const removeTitle = (name: string) => `Remove ${name} from the queue?`;
export const removeDescription = (run: Pick<Run, 'started'>) =>
  run.started
    ? 'It stops waiting and keeps what it trained so far. You can resume it later.'
    : 'It has not started yet, so nothing is lost: it leaves the queue and the runs list. You can start it again from New run.';
export const queueToastKey = (id: string) => `run-queue:${id}`;
export const removedToast = (run: Pick<Run, 'id' | 'name'>): void =>
  void toast.success(`Removed ${run.name} from the queue`, undefined, undefined, { key: queueToastKey(run.id) });

/** Applies an optimistic queue move, reverts on failure, and toasts the outcome. */
export async function moveQueued(
  run: Pick<Run, 'id' | 'name'>, req: QueueRequest, apply: () => () => void, refresh: () => void, training?: Pick<Run, 'name'> | null,
): Promise<Run | null> {
  const undo = apply();
  try {
    const r = await hub.api.moveRun(run.id, req);
    runsChanged();
    if ('action' in req && req.action === 'start') {
      if (r.queue_position == null) toast.success(`Starting ${r.name}`);
      else toast.success(`${r.name} starts next`, training ? `When ${training.name} finishes.` : undefined);
    }
    return r;
  } catch (e) {
    undo();
    if (e instanceof ApiError && e.code === 'run_not_queued') (toast.info('It already started', `${run.name} left the queue before the move.`), refresh());
    else toast.error(e, `Could not move ${run.name}`);
    return null;
  }
}

/** Removes a queued run (deletes if never started, stops if resumed). */
export async function removeQueued(run: Pick<Run, 'id' | 'started'>): Promise<Run | null> {
  const r = run.started ? await hub.api.stopRun(run.id) : (await hub.api.deleteRun(run.id), null);
  runsChanged();
  return r;
}

/** Builds canonical queue action menu items (`Start next`, `Move up`, `Move down`, `Remove from queue`). */
export const queueItems = (
  position: number, waiting: number, training: Pick<Run, 'name'> | null | undefined, move: (req: QueueRequest) => void, remove: () => void,
): MenuItem[] => [
  ...(position > 1 || !training ? [{ label: startLabel(training), icon: ChevronsUp, onclick: () => move({ action: 'start' }) }] : []),
  ...(position > 1 ? [{ label: 'Move up', icon: ArrowUp, onclick: () => move({ action: 'up' }) }] : []),
  ...(position < waiting ? [{ label: 'Move down', icon: ArrowDown, onclick: () => move({ action: 'down' }) }] : []),
  { label: REMOVE_LABEL, icon: X, danger: true, onclick: remove },
];

/** Sums remaining time of the active run (`left`) and queued runs ahead (`lengths`), flagging unknown parts as a floor. */
export function queueWait(left: number | null | undefined, lengths: readonly Length[]): { lo: number; hi: number; known: boolean } | null {
  const parts: Length[] = [...(left === undefined ? [] : [left === null ? null : { lo: left, hi: left }]), ...lengths];
  const got = parts.filter((p): p is { lo: number; hi: number } => p !== null);
  return got.length ? { lo: got.reduce((a, p) => a + p.lo, 0), hi: got.reduce((a, p) => a + p.hi, 0), known: got.length === parts.length } : null;
}

interface QueueSource { run: () => Run | undefined; live: LiveRun; others: Resource<Run[]>; system: Resource<SystemInfo>; }

/** Derives queue placement, wait estimates, and optimistic reorder action for a run detail page. */
export function queueState({ run, live, others, system }: QueueSource) {
  const ahead = computed(() => others.data?.find((r) => r.status === 'running' || r.status === 'stopping'));
  const queueCtl = computed(() => hasFeature(system.data, 'queue_control'));
  const place = computed(() => { const r = run(); return r?.status === 'queued' && queueCtl.get() ? (r.queue_position ?? null) : null; });
  const queue = computed(() =>
    (others.data ?? []).filter((r) => r.status === 'queued' && r.queue_position != null).sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0)),
  );
  const waitingCount = computed(() => Math.max(live.waiting ?? 0, queue.get().length, place.get() ?? 0));
  const before = computed(() => { const p = place.get(); return p && p > 1 ? queue.get().find((r) => r.id !== run()?.id && r.queue_position === p - 1) : undefined; });
  const inFront = computed(() => { const p = place.get(); return p && p > 1 ? queue.get().filter((r) => r.id !== run()?.id && (r.queue_position ?? 0) < p) : []; });
  const frontKey = computed(() => inFront.get().map((r) => r.id).join(' '));
  const frontLengths = new Resource(async (s) => {
    const key = frontKey.get(), rs = untrack(() => inFront.get());
    if (!key || !hasFeature(system.data, 'run_estimate')) return { key, lengths: rs.map((): Length => null) };
    const lengths = await Promise.all(
      rs.map((r) => hub.api.estimateRun(withoutInexactSeed({ ...r.config, name: r.name }), s).then((e): Length => ({ lo: e.est_total_s_low, hi: e.est_total_s_high }), (): Length => null)),
    );
    return { key, lengths };
  });
  const lengths = computed<Length[]>(() => (frontLengths.data?.key === frontKey.get() ? frontLengths.data.lengths : inFront.get().map(() => null)));
  const wait = computed(() => queueWait(ahead.get() ? settledEta(ahead.get()!) : undefined, lengths.get()));
  const frontTime = computed(() => {
    const all = queueWait(undefined, lengths.get());
    return all?.known ? timeRange(all.lo, all.hi) : inFront.get().length > 1 ? 'lengths not known yet' : 'length not known yet';
  });
  const starting = computed(() => !run()?.cloud && run()?.status === 'queued' && !!others.data && !ahead.get() && (place.get() ?? 1) === 1);
  const canStart = computed(() => place.get() !== null && (place.get()! > 1 || !ahead.get()) && !starting.get());

  let mounted = true;
  onCleanup(() => (mounted = false));

  async function move(req: QueueRequest) {
    const cur = untrack(run);
    if (!cur) return;
    const { id } = cur, epoch = hub.epoch;
    const refresh = () => {
      if (!mounted || hub.epoch !== epoch) return;
      void others.refresh();
      const tok = live.queueToken?.();
      hub.api.run(id).then((r) => {
        if (!mounted || hub.epoch !== epoch) return;
        if (tok && live.applyQueueSnapshot) return live.applyQueueSnapshot(id, r, tok);
        if (r.status === 'queued' && live.run?.status !== 'queued') return;
        if (live.run?.id === id) live.run = { ...live.run, status: r.status, started: r.started, queue_position: r.queue_position ?? null, resolved: r.resolved ?? live.run.resolved };
      }, () => {});
    };
    const moveTok = live.queueToken?.();
    const r = await moveQueued(cur, req, () => {
      const list = others.data, prev = live.run?.queue_position ?? null;
      const optimisticList = list ? withQueueMove(list, id, req) : null;
      if (optimisticList) others.set(optimisticList);
      const next = optimisticList?.find((x) => x.id === id)?.queue_position ?? null;
      if (live.run?.id === id && next != null) live.run = { ...live.run, queue_position: next };
      return () => {
        if (!mounted || hub.epoch !== epoch) return;
        if (list && others.data === optimisticList) others.set(list);
        else void others.refresh();
        if (live.run?.id === id && next != null) {
          const curTok = live.queueToken?.();
          const stillOwned = !moveTok || !curTok || (curTok.viewSeq === moveTok.viewSeq && curTok.statusSeq === moveTok.statusSeq && curTok.queueSeq === moveTok.queueSeq);
          if (stillOwned && live.run.queue_position === next) live.run = { ...live.run, queue_position: prev };
          else refresh();
        }
      };
    }, refresh, untrack(() => ahead.get()));
    if (!r || !mounted || hub.epoch !== epoch) return;
    if (moveTok && live.applyQueueSnapshot) live.applyQueueSnapshot(id, r, moveTok);
    else if (live.run?.id === id) live.run = { ...live.run, queue_position: r.queue_position ?? null };
    void others.refresh();
  }

  return { ahead, place, queue, waitingCount, before, inFront, wait, frontTime, starting, canStart, move };
}
