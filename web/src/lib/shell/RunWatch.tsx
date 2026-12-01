/** App-wide run-list poller (2 s) publishing `watched` state and emitting toasts when active runs finish or fail. */
import { effect, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Run } from '$lib/api/types';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { watched } from './runList';
import { runEndMessage, runEnds } from './runWatch';

export default function RunWatch(): JSX.Element {
  const runs = new Resource((s) => hub.api.runs(s), { poll: 2000 });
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
