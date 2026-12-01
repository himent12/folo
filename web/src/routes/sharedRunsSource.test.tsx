// @vitest-environment happy-dom
// Routes that read GET /api/runs reuse the shell's RunWatch Resource (`watched.source`) via `startFrom`
// so navigating across pages never fires a redundant initial /api/runs request.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import { router } from '$lib/router';
import { watched } from '$lib/shell/runList';
import BenchLoop from './BenchLoop';
import Models from './Models';
import Playground from './Playground';
import Run from './Run';
import RunCompare from './RunCompare';
import RunNew from './RunNew';
import Runs from './Runs';
import { deferred, mountView, openRoute, setupHub, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

async function mountSharedSource() {
  let shared!: Resource<Awaited<ReturnType<typeof hub.api.runs>>>;
  function ShellSource() {
    shared = new Resource((s) => hub.api.runs(s));
    watched.source = shared;
    return <div />;
  }
  mountView(() => <ShellSource />);
  await until(() => shared.data, 'shared runs data');
  return shared;
}

const CASES: [string, () => JSX.Element, (runId: string) => string][] = [
  ['Runs', () => <Runs />, () => '/runs'],
  ['Run', () => <Run />, (id) => `/runs/${id}`],
  ['Models', () => <Models />, () => '/models'],
  ['Playground', () => <Playground />, () => '/playground'],
  ['RunCompare', () => <RunCompare />, (id) => `/runs/compare?ids=${id}`],
  ['RunNew', () => <RunNew />, () => '/runs/new'],
  ['BenchLoop', () => <BenchLoop />, () => '/benchmarks/bench_01/loops/loop_01'],
];

describe('shared watched.source reuse across routes', () => {
  it.each(CASES)('%s reuses a fresh watched.source without issuing a duplicate api.runs() call', async (_name, renderPage, path) => {
    const api = setupHub('normal', { bumpEpoch: true });
    const runsSpy = vi.spyOn(api, 'runs');
    const shared = await mountSharedSource();
    expect(runsSpy).toHaveBeenCalledTimes(1);

    openRoute(path(shared.data![0]!.id), renderPage, { replace: false, syncHistory: false });
    await Promise.resolve();
    flushSync();
    expect(runsSpy).toHaveBeenCalledTimes(1);
  });

  it('invalidates watched.source on runsChanged() so routes fetch post-mutation runs without clearing updated', async () => {
    const api = setupHub('normal', { bumpEpoch: true });
    const baseRuns = await api.runs();
    let list = baseRuns;
    const runsSpy = vi.spyOn(api, 'runs').mockImplementation(async () => list);
    const shared = await mountSharedSource();
    const updatedBefore = shared.updated;
    expect(updatedBefore).not.toBeNull();
    expect(runsSpy).toHaveBeenCalledTimes(1);

    const held = deferred();
    list = baseRuns.slice(1);
    let call = 0;
    runsSpy.mockImplementation(async () => (++call === 1 && (await held.promise), list));
    runsChanged();
    expect(shared.updated).toBe(updatedBefore);

    const { target } = openRoute('/runs', () => <Runs />, { replace: false, syncHistory: false });
    expect(target.textContent).not.toContain(baseRuns[0]!.name);

    held.resolve();
    await until(() => target.textContent?.includes(baseRuns[1]!.name), 'updated runs');
    expect(target.textContent).not.toContain(baseRuns[0]!.name);
  });

  it('RunCompare confirms missing IDs with a fresh read before dropping them from a borrowed watched.source snapshot', async () => {
    const api = setupHub('normal', { bumpEpoch: true });
    const baseRuns = (await api.runs()).filter((r) => r.status !== 'queued');
    const a = baseRuns[0]!;
    const fresh = { ...a, id: 'run_fresh_ext', name: 'fresh-ext' };
    let current = baseRuns;
    vi.spyOn(api, 'runs').mockImplementation(async () => current);
    const realMetrics = api.runMetrics.bind(api);
    vi.spyOn(api, 'runMetrics').mockImplementation((id, s) => realMetrics(id === fresh.id ? a.id : id, s));
    await mountSharedSource();

    current = [...baseRuns, fresh];
    const first = openRoute(`/runs/compare?ids=${a.id},${fresh.id}`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => first.target.textContent?.includes('fresh-ext'), 'fresh run confirmed');
    expect(router.route.query.get('ids')).toBe(`${a.id},${fresh.id}`);

    first.unmount();
    current = baseRuns;
    openRoute(`/runs/compare?ids=${a.id},run_deleted`, () => <RunCompare />, { replace: false, syncHistory: false });
    await until(() => router.route.query.get('ids') === a.id, 'deleted run dropped');
  });
});
