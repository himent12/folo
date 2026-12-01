// @vitest-environment happy-dom
// The run page's Stop and Resume (issue #382, review of PR #389): Stop goes through LiveRun.stop,
// Resume is offered in the palette except on mock/demo servers and deduplicates in-flight triggers,
// and Stop dialog state / pre-stop epoch count stay isolated across navigation.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import { parse, router } from '$lib/router';
import { pageCommandList } from '$lib/shell/pageCommands';
import { toast } from '$lib/ui/toast';
import Run from './Run';
import {
  click,
  deferred,
  findByText,
  openRoute,
  q,
  settle,
  teardownRoute,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

async function open(status: string, api = new MockApi('normal', 0)) {
  const run = (await api.runs()).find((r) => r.status === status)!;
  const { target } = openRoute(`/runs/${run.id}`, () => <Run />, { api, syncHistory: false });
  await until(() => q('button[aria-label="More run actions"]', target), 'the page');
  return { api, run, target };
}

async function triggerStop(target: HTMLElement) {
  click(await until(() => findByText(target, 'Stop'), 'Stop button'));
  const confirm = await until(() => findByText(document, 'Stop run', 'dialog[open] button'), 'Stop confirm');
  click(confirm);
  return confirm;
}

describe('the run page', () => {
  it('stops a run through its live view', async () => {
    const stop = vi.spyOn(LiveRun.prototype, 'stop');
    const { target } = await open('running');
    await triggerStop(target);
    await until(() => stop.mock.calls.length > 0 && !findByText(document, 'Stop run', 'dialog[open] button'), 'stop done');
  });

  it('offers Resume in the palette except on mock/demo servers, and prevents duplicate in-flight resumeRun calls', async () => {
    const { api, run } = await open('stopped');
    const hasResume = () => pageCommandList.items.some((x) => x.id === 'run-resume');
    await until(() => pageCommandList.items.length > 0, 'commands');
    expect(hasResume()).toBe(false);

    hub.mode = 'live';
    hub.serverMock = false;
    await until(hasResume, 'Resume');
    hub.serverMock = true;
    flushSync();
    expect(hasResume()).toBe(false);
    hub.serverMock = null;
    flushSync();
    expect(hasResume()).toBe(true);

    const gate = deferred<typeof run>();
    const resumeSpy = vi.spyOn(api, 'resumeRun').mockReturnValue(gate.promise);
    const cmd = pageCommandList.items.find((x) => x.id === 'run-resume')!;
    cmd.run();
    cmd.run();
    flushSync();
    expect(resumeSpy).toHaveBeenCalledTimes(1);
    gate.resolve({ ...run, status: 'running' });
    await Promise.resolve();
    await Promise.resolve();
  });

  it('resets Stop dialog state on navigation and ignores late errors from the previous run', async () => {
    const { api, target } = await open('running');
    const other = (await api.runs()).find((r) => r.status === 'completed')!;
    const gate = deferred<never>();
    vi.spyOn(api, 'stopRun').mockReturnValue(gate.promise);
    await triggerStop(target);

    router.route = parse(`#/runs/${other.id}`);
    await until(() => target.textContent?.includes(other.name), 'other run');
    expect(q('dialog[open]')).toBeNull();

    gate.reject(new Error('network down'));
    await settle();
    expect(q('dialog[open]')).toBeNull();
  });

  it('uses the finished-epoch count captured before Stop when a stopping response arrives after navigation', async () => {
    const api = new MockApi('normal', 0);
    const runs = await api.runs();
    const running = runs.find((r) => r.status === 'running')!;
    const other = runs.find((r) => r.status === 'completed')!;
    const [realRun, realMetrics] = [api.run.bind(api), api.runMetrics.bind(api)];
    vi.spyOn(api, 'run').mockImplementation(async (id) => (id === running.id ? { ...(await realRun(id)), epoch: 1 } : realRun(id)));
    vi.spyOn(api, 'runMetrics').mockImplementation(async (id, ...rest) => (id === running.id ? { ...(await realMetrics(id, ...rest)), epochs: [] } : realMetrics(id, ...rest)));
    const gate = deferred<typeof running>();
    vi.spyOn(api, 'stopRun').mockReturnValue(gate.promise);

    const { target } = openRoute(`/runs/${running.id}`, () => <Run />, { api, syncHistory: false });
    await triggerStop(target);

    router.route = parse(`#/runs/${other.id}`);
    await until(() => target.textContent?.includes(other.name), 'other run');
    const infoSpy = vi.spyOn(toast, 'info');
    gate.resolve({ ...running, status: 'stopping', epoch: 1 });
    await settle();

    const msg = infoSpy.mock.calls.map((args) => args.join(' ')).join(' ');
    expect(msg).toContain(`Stopping ${running.name}`);
    expect(msg).toContain('No epoch had finished yet');
    expect(msg).not.toContain('checkpoint from epoch 1');
  });
});
