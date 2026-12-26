// App-wide run-list poller (2 s) publishing `watched` state and emitting toasts when active runs finish or fail.
import { effect, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { fetchWatchedRuns } from '$lib/api/runs';
import type { Run } from '$lib/api/types';
import { score } from '$lib/format';
import { isOom } from '$lib/oom';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { watched } from './runList';

type RunEnd = { run: Run; kind: 'completed' | 'failed' | 'oom' };
const ACTIVE = new Set(['running', 'stopping']);

/** Runs that moved from active training in `prev` to completed/failed/oom in `next`. */
export function runEnds(prev: readonly Run[] | undefined, next: readonly Run[]): RunEnd[] {
  if (!prev) return [];
  const was = new Map(prev.map((r) => [r.id, r.status])), out: RunEnd[] = [];
  for (const run of next) {
    const before = was.get(run.id);
    if (!before || !ACTIVE.has(before)) continue;
    if (run.status === 'completed') out.push({ run, kind: 'completed' });
    else if (run.status === 'failed') out.push({ run, kind: isOom(run.error, run.error_code) ? 'oom' : 'failed' });
  }
  return out;
}

/** Builds structured toast title/detail lines for a finished or failed run. */
export function runEndMessage({ run, kind }: RunEnd): { tone: 'success' | 'error'; title: string; detail: string[] } {
  if (kind === 'completed') return { tone: 'success', title: run.name, detail: ['Finished training', run.best ? `best mAP50-95 ${score(run.best.map50_95)} at epoch ${run.best.epoch}` : `${run.epochs} epochs`] };
  return {
    tone: 'error', title: run.name,
    detail: kind === 'oom' ? [`Ran out of GPU memory at epoch ${run.epoch}`, 'its page has smaller settings'] : [`Failed at epoch ${run.epoch}`, 'its page has the error and the log'],
  };
}

export default function RunWatch(): JSX.Element {
  const runs = new Resource(fetchWatchedRuns, { poll: 2000 });
  watched.source = runs;
  effect(() => () => { if (watched.source === runs) watched.source = undefined; });
  let prev: Run[] | undefined;
  effect(() => { void hub.epoch; prev = undefined; });
  effect(() => {
    const next = runs.data, staleSince = runs.stale !== undefined ? runs.updated : null, seq = runs.committedSeq;
    untrack(() => {
      watched.publish(next, staleSince, seq);
      if (!next) return;
      for (const e of runEnds(prev, next)) {
        if (router.route.name === 'run' && router.route.params.id === e.run.id) continue;
        const id = e.run.id;
        toast.show({ ...runEndMessage(e), action: { label: 'Open run', run: () => router.go(`/runs/${id}`) } });
      }
      prev = next;
    });
  });
  return null;
}
