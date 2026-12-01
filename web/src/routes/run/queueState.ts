// Reactive queue position, wait-time estimation, and optimistic queue moves for a queued run page.
import { computed, onCleanup, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { LiveRun } from '$lib/api/live';
import { settledEta } from '$lib/api/progress';
import { hasFeature, withQueueMove } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import type { QueueRequest, Run, SystemInfo } from '$lib/api/types';
import { withoutInexactSeed } from '$lib/seed';
import { timeRange } from '$lib/throughput';
import { moveQueued, queueWait, type Length } from './queueActions';

/** Inputs read by `queueState`. */
export interface QueueSource {
  run: () => Run | undefined;
  live: LiveRun;
  others: Resource<Run[]>;
  system: Resource<SystemInfo>;
}

/** Derives queue placement, wait estimates, and optimistic reorder action for a run detail page. */
export function queueState({ run, live, others, system }: QueueSource) {
  const ahead = computed(() => others.data?.find((r) => r.status === 'running' || r.status === 'stopping'));
  const queueCtl = computed(() => hasFeature(system.data, 'queue_control'));
  const place = computed(() => {
    const r = run();
    return r?.status === 'queued' && queueCtl.get() ? (r.queue_position ?? null) : null;
  });
  const queue = computed(() =>
    (others.data ?? []).filter((r) => r.status === 'queued' && r.queue_position != null).sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0)),
  );
  const waitingCount = computed(() => Math.max(live.waiting ?? 0, queue.get().length, place.get() ?? 0));
  const before = computed(() => {
    const p = place.get();
    return p && p > 1 ? queue.get().find((r) => r.id !== run()?.id && r.queue_position === p - 1) : undefined;
  });
  const inFront = computed(() => {
    const p = place.get();
    return p && p > 1 ? queue.get().filter((r) => r.id !== run()?.id && (r.queue_position ?? 0) < p) : [];
  });
  const frontKey = computed(() => inFront.get().map((r) => r.id).join(' '));
  const frontLengths = new Resource(async (s) => {
    const key = frontKey.get();
    const rs = untrack(() => inFront.get());
    if (!key || !hasFeature(system.data, 'run_estimate')) return { key, lengths: rs.map((): Length => null) };
    const lengths = await Promise.all(
      rs.map((r) =>
        hub.api.estimateRun(withoutInexactSeed({ ...r.config, name: r.name }), s).then(
          (e): Length => ({ lo: e.est_total_s_low, hi: e.est_total_s_high }),
          (): Length => null,
        ),
      ),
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
    const { id } = cur;
    const epoch = hub.epoch;
    const refresh = () => {
      if (!mounted || hub.epoch !== epoch) return;
      void others.refresh();
      const tok = live.queueToken?.();
      hub.api.run(id).then(
        (r) => {
          if (!mounted || hub.epoch !== epoch) return;
          if (tok && live.applyQueueSnapshot) return live.applyQueueSnapshot(id, r, tok);
          if (r.status === 'queued' && live.run?.status !== 'queued') return;
          if (live.run?.id === id) live.run = { ...live.run, status: r.status, started: r.started, queue_position: r.queue_position ?? null, resolved: r.resolved ?? live.run.resolved };
        },
        () => {},
      );
    };
    const moveTok = live.queueToken?.();
    const r = await moveQueued(
      cur,
      req,
      () => {
        const list = others.data;
        const prev = live.run?.queue_position ?? null;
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
      },
      refresh,
      untrack(() => ahead.get()),
    );
    if (!r || !mounted || hub.epoch !== epoch) return;
    if (moveTok && live.applyQueueSnapshot) live.applyQueueSnapshot(id, r, moveTok);
    else if (live.run?.id === id) live.run = { ...live.run, queue_position: r.queue_position ?? null };
    void others.refresh();
  }

  return { ahead, place, queue, waitingCount, before, inFront, wait, frontTime, starting, canStart, move };
}
