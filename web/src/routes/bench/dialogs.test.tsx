// @vitest-environment happy-dom
// Bench dialogs: in-flight submit guards, onbeforeclose while busy, and lazy NewLoopDialog benchResult fetching.
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Bench, BenchLoop, BenchResult } from '$lib/api/types';
import { router } from '$lib/router';
import EditBenchDialog from './EditBenchDialog';
import NewBenchDialog from './NewBenchDialog';
import NewLoopDialog from './NewLoopDialog';
import { button, click, deferred, findTeacherFixture, q, submitForm, typeInput, useBenchDom, waitUntil } from './testHelpers';

const env = useBenchDom();
const dlgBtn = (name: string | RegExp) => button(name, q('dialog', env.target) ?? env.target);
const startBtn = () => dlgBtn(/^Start/)!;

async function submitNewBench(name: string) {
  const gate = deferred<Bench>();
  const createSpy = vi.spyOn(hub.api, 'createBench').mockImplementation(() => gate.promise);
  const goSpy = vi.spyOn(router, 'go').mockImplementation(() => {});
  const open = signal(true);
  env.mount(() => <NewBenchDialog bind:open={open} />);
  await waitUntil(() => q('dialog select option', env.target), 'datasets');
  typeInput(q<HTMLInputElement>('dialog input', env.target), name);
  submitForm(q('dialog', env.target));
  expect(createSpy).toHaveBeenCalledTimes(1);
  return { gate, goSpy, open };
}

function assertBusyCancelBlocked() {
  expect(dlgBtn('Cancel')!.disabled).toBe(true);
  const cancelEv = new Event('cancel', { cancelable: true });
  q('dialog', env.target).dispatchEvent(cancelEv);
  expect(cancelEv.defaultPrevented).toBe(true);
}

describe('Bench dialogs async & busy guards', () => {
  it('NewBenchDialog & EditBenchDialog block Cancel/Escape while busy and ignore stale settlements after unmount or reopen', async () => {
    const a = await submitNewBench('Road signs');
    assertBusyCancelBlocked();
    env.unmount();
    a.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_new', name: 'Road signs', images: 10 });
    await new Promise((r) => setTimeout(r, 10));
    expect(a.goSpy).not.toHaveBeenCalled();

    vi.restoreAllMocks();
    const b = await submitNewBench('Draft one');
    b.open.set(false);
    flushSync();
    b.open.set(true);
    flushSync();
    b.gate.resolve({ ...(await hub.api.benches())[0]!, id: 'bn_old', name: 'Draft one', images: 10 });
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect([b.open.get(), b.goSpy.mock.calls.length]).toEqual([true, 0]);

    const bench = (await hub.api.benches())[0]!;
    const editGate = deferred<void>();
    const editOpen = signal(true);
    const onsave = vi.fn(() => editGate.promise);
    env.mount(() => <EditBenchDialog bind:open={editOpen} bench={bench} onsave={onsave} />);
    typeInput(q<HTMLInputElement>('dialog input', env.target), `${bench.name} v2`);
    submitForm(q('dialog', env.target));
    expect(onsave).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked();
    env.unmount();
    editGate.reject(new Error('late error'));
    await new Promise((r) => setTimeout(r, 10));
    expect(editOpen.get()).toBe(true);
  });

  it('NewLoopDialog fetches lazily on open, holds Start until threshold resolves, and guards busy dismissal', async () => {
    const f = await findTeacherFixture(true);
    const resultSpy = vi.spyOn(hub.api, 'benchResult');
    const open = signal(false);
    const mountLoop = (onstarted = vi.fn()) =>
      env.mount(() => (
        <NewLoopDialog bind:open={open} bench={f.bench} models={f.models} datasets={f.datasets} jobs={f.jobs} entries={f.entries} teacher={f.teacher} onstarted={onstarted} />
      ));
    mountLoop();
    await new Promise((r) => setTimeout(r, 20));
    expect(resultSpy).not.toHaveBeenCalled();
    open.set(true);
    flushSync();
    await vi.waitFor(() => expect(resultSpy).toHaveBeenCalledTimes(1));

    const resGate = deferred<BenchResult>();
    vi.spyOn(hub.api, 'benchResult').mockImplementation(() => resGate.promise);
    const startGate = deferred<BenchLoop>();
    const startSpy = vi.spyOn(hub.api, 'startBenchLoop').mockImplementation(() => startGate.promise);
    const onstarted = vi.fn();
    open.set(true);
    mountLoop(onstarted);

    expect(startBtn().disabled).toBe(true);
    expect(q('dialog [data-gate-why]')?.textContent).toContain('Reading');
    resGate.resolve({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: null } });
    const confInput = await waitUntil(() => q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), 'conf input');
    expect(startBtn().disabled).toBe(true);

    typeInput(confInput, '0.35');
    expect(startBtn().disabled).toBe(false);
    submitForm(q('dialog', env.target));
    expect(startSpy).toHaveBeenCalledTimes(1);
    assertBusyCancelBlocked();

    env.unmount();
    startGate.resolve({} as BenchLoop);
    await new Promise((r) => setTimeout(r, 10));
    expect(onstarted).not.toHaveBeenCalled();
  });

  it('offers Retry or explicit confidence when reading fails, and focuses confidence input when Retry returns null threshold', async () => {
    const f = await findTeacherFixture(true);
    const resSpy = vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: 0.4 } });
    const open = signal(true);
    const mountLoop = () =>
      env.mount(() => (
        <NewLoopDialog bind:open={open} bench={f.bench} models={f.models} datasets={f.datasets} jobs={f.jobs} entries={f.entries} teacher={f.teacher} onstarted={vi.fn()} />
      ));
    mountLoop();

    await waitUntil(() => dlgBtn('Retry'), 'Retry button');
    expect(q('dialog')?.textContent).not.toContain('reading its entry…');
    expect(startBtn().disabled).toBe(true);
    expect(q('dialog [data-gate-why]')?.textContent).toContain('Could not read');

    const sw = q<HTMLInputElement>('dialog .conf input[type="checkbox"]');
    click(sw);
    typeInput(q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]'), '0.35');
    expect(startBtn().disabled).toBe(false);
    click(sw);
    expect(startBtn().disabled).toBe(true);
    click(dlgBtn('Retry')!);
    await waitUntil(() => !startBtn().disabled, 'Start enabled after retry');
    expect(resSpy).toHaveBeenCalledTimes(2);

    const retryGate = deferred<BenchResult>();
    vi.spyOn(hub.api, 'benchResult').mockRejectedValueOnce(new Error('offline')).mockImplementationOnce(() => retryGate.promise);
    mountLoop();
    const retry = await waitUntil(() => dlgBtn('Retry'), 'Retry');
    retry.focus();
    click(retry);
    await vi.waitFor(() => {
      flushSync();
      expect(document.activeElement).toBe(q('dialog .conf input[type="checkbox"]'));
    });

    retryGate.resolve({ ...f.realRes, self_labeling: { ...f.realRes.self_labeling, threshold: null } });
    await waitUntil(() => {
      const el = q<HTMLInputElement>('dialog input[placeholder="e.g. 0.30"]');
      return el && document.activeElement === el ? el : null;
    }, 'focus on confidence input');
    expect(q<HTMLInputElement>('dialog .conf input[type="checkbox"]').disabled).toBe(true);
  });
});
