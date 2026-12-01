// @vitest-environment happy-dom
// BenchEntry and BenchLoop async stop/remove actions: settling after unmount or a server switch (hub.epoch) must not
// mutate live state, show stale toasts, or hijack navigation.
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import BenchEntryPage from '../BenchEntry';
import BenchLoopPage from '../BenchLoop';
import { button, deferred, useBenchDom, waitUntil } from './testHelpers';

const env = useBenchDom();

const TARGETS = [
  { kind: 'entry' as const, label: 'Delete entry', method: 'deleteBenchEntry' as const, comp: BenchEntryPage },
  { kind: 'loop' as const, label: 'Delete loop', method: 'deleteBenchLoop' as const, comp: BenchLoopPage },
];

async function findTerminatedPath(kind: 'entry' | 'loop') {
  for (const b of await hub.api.benches()) {
    const items = kind === 'entry' ? await hub.api.benchEntries(b.id) : await hub.api.benchLoops(b.id);
    const found = items.find((x) => x.status === 'done' || x.status === 'stopped' || x.status === 'failed');
    if (found) return `/benchmarks/${b.id}/${kind === 'entry' ? 'entries' : 'loops'}/${found.id}`;
  }
  throw new Error(`no terminated ${kind} found`);
}

async function openDeleteDialog(t: (typeof TARGETS)[number]) {
  const path = await findTerminatedPath(t.kind);
  env.route(t.comp, path);
  (await waitUntil(() => env.target.querySelector<HTMLButtonElement>('button[aria-haspopup="menu"]'), 'overflow menu')).click();
  flushSync();
  (await waitUntil(() => [...env.target.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')].find((b) => b.textContent?.includes(t.label)), t.label)).click();
  flushSync();
  const confirmBtn = await waitUntil(() => button(t.label, document.querySelector('dialog[open]') ?? undefined), `confirm ${t.label}`);
  return { path, confirmBtn };
}

describe('BenchEntry / BenchLoop stale async stop and delete guards', () => {
  it.each(TARGETS)('ignores a $method completion after a server switch (hub.epoch change)', async (t) => {
    const gate = deferred<void>();
    const delSpy = vi.spyOn(hub.api, t.method).mockImplementation(() => gate.promise);
    const { confirmBtn } = await openDeleteDialog(t);
    confirmBtn.click();
    flushSync();
    expect(delSpy).toHaveBeenCalledTimes(1);

    hub.epoch++;
    flushSync();
    expect(document.querySelector('dialog[open]')).toBeNull();
    gate.resolve();
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(toast.items).toEqual([]);
    expect(document.querySelector('dialog[open]')).toBeNull();
  });

  it.each(TARGETS)('refuses $method when submitted while lazy navigation is already heading elsewhere', async (t) => {
    const delSpy = vi.spyOn(hub.api, t.method).mockResolvedValue(undefined);
    const { path, confirmBtn } = await openDeleteDialog(t);

    const hold = router.holdWhile((to) => to.name === 'runs');
    env.onCleanup(hold);
    router.go('/runs');
    expect(router.location.path).toBe('/runs');
    expect(router.route.path).toBe(path);
    confirmBtn.click();
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(delSpy).not.toHaveBeenCalled();
    expect(router.location.path).toBe('/runs');
  });
});
