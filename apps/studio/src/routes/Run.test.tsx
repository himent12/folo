// @vitest-environment happy-dom
// Consolidated Run & Runs route tests: lifecycle, metrics/dataset failures, Stop/Resume, layout/reading order, #327 final results,
// Runs table geometry/column parity, URL sync, selection cap, ⋯ menus, queue management, and cloud hand-over phases.
import { flush as flushSync } from 'fw';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi, type Scenario } from '$lib/api/mock';
import { Reach } from '$lib/api/reach';
import type { Dataset, Epoch, Run as RunT, RunMetrics, Step } from '$lib/api/types';
import { duration } from '$lib/format';
import { parse, router } from '$lib/router';
import { page as pageMeta } from '$lib/shell/crumbs';
import { pageCommandList } from '$lib/shell/pageCommands';
import { toast } from '$lib/ui/toast';
import Run from './Run';
import Runs from './Runs';
import {
  btn, click, deferred, expectDisabledToolbar, findByText, loadBaseCss, looseHeaders, mountView, openRoute, q, qa, readSource,
  resetSubcase, settle, setViewportWidth, stubAnimationFrames, stubClipboard, stubMatchMedia, tableColumns, teardownRoute, textOf, tickFake, typeIn, until,
} from './routeTestHarness.testing';

beforeAll(loadBaseCss);
afterEach(teardownRoute);

const NEVER = /ended before its first|not validated/;
const headerButtons = (t: HTMLElement) => qa('header .actions a, header .actions button', t).map((b) => b.textContent?.trim()).filter(Boolean);

async function openRun(
  pick: (rs: RunT[]) => RunT,
  opts: {
    change?: Partial<RunT>; tier?: 'wide' | 'tablet' | 'phone'; nothing?: boolean; ready?: string;
    splits?: Partial<Dataset['splits']> | null; classes?: string[]; prep?: (api: MockApi, run: RunT) => void;
  } = {},
) {
  if (opts.tier) {
    stubMatchMedia((mq) => (mq.includes('max-width: 767px') ? opts.tier === 'phone' : mq.includes('max-width: 1023px') ? opts.tier !== 'wide' : false));
  }
  const api = new MockApi('normal', 0);
  const run = { ...pick(await api.runs()), ...opts.change };
  const get = api.run.bind(api);
  api.run = (id, ...rest) => (id === run.id ? Promise.resolve(run) : get(id, ...rest));
  const datasets = api.datasets.bind(api);
  const mine = (d: Dataset) => d.id === run.config.dataset_id;
  if (opts.splits === null) api.datasets = async () => (await datasets()).filter((d) => !mine(d));
  else if (opts.splits) api.datasets = async () => (await datasets()).map((d) => (mine(d) ? { ...d, splits: opts.splits as Dataset['splits'] } : d));
  else if (opts.classes) api.datasets = async () => (await datasets()).map((d) => (mine(d) ? { ...d, classes: opts.classes! } : d));
  if (opts.nothing) {
    const metrics = api.runMetrics.bind(api);
    api.runMetrics = async (id, ...rest) => ({ ...(await metrics(id, ...rest)), epochs: (await metrics(id, ...rest)).epochs.map((e) => ({ ...e, val: { ...e.val, map50_95: 0 } })) });
  }
  opts.prep?.(api, run);
  const { target } = openRoute(`/runs/${run.id}`, () => <Run />, { api, syncHistory: false });
  if (opts.ready) await until(() => q(opts.ready!, target), opts.ready);
  return { api, run, target };
}

async function triggerStop(target: HTMLElement) {
  click(await until(() => findByText(target, 'Stop'), 'Stop button'));
  click(await until(() => findByText(document, 'Stop run', 'dialog[open] button'), 'Stop confirm'));
}

describe('Run route lifecycle, failures, and dataset removal', () => {
  const openNever = async (change: Partial<RunT>, steps: Step[] = [], ready = '.metrics .never', prep?: (api: MockApi) => void) =>
    openRun((rs) => rs.find((r) => r.status === 'completed')!, {
      change: { epoch: 0, step: 0, best: null, model_id: null, ...change }, ready,
      prep: (api) => {
        api.runMetrics = async () => ({ steps, epochs: [] });
        api.runLogs = async () => ({ lines: [{ t: '2026-11-11T10:00:00Z', level: 'error', message: 'dataset folder not found' }], total: 1 });
        prep?.(api);
      },
    });

  it('handles not-found and delete replacement', async () => {
    const { target: t404 } = openRoute('/runs/run_nope', () => <Run />, { api: 'normal' });
    await until(() => t404.textContent?.includes('Run not found'), 'not-found');
    expect([
      t404.textContent?.includes('This run was deleted or the link is wrong.'), t404.textContent?.includes('Check the run id'),
      qa('.err', t404).length, qa('a, button', t404).filter((b) => b.textContent?.trim() === 'All runs').length,
      q('.page > header a[href="#/runs"]', t404)?.textContent?.trim(), q('.err a, .err button', t404),
    ]).toEqual([true, false, 1, 1, 'All runs', null]);

    // Delete replaces history entry with /runs
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { target: tDel } = await openRun((rs) => rs.find((r) => r.status === 'completed')!, { ready: 'button[aria-label="More run actions"]' });
    click(q<HTMLButtonElement>('button[aria-label="More run actions"]', tDel)!);
    findByText(document, 'Delete run', '[role="menuitem"]')!.click();
    click(await until(() => findByText(document, /^Delete run/, 'dialog[open] button'), 'confirm'));
    await until(() => go.mock.calls.length > 0, 'navigation');
    expect(go).toHaveBeenCalledWith('/runs', { replace: true });
    go.mockRestore();
  });

  it('shows single Retry on metrics failure while log still loads', async () => {
    // Metrics failure shows single Retry while log still loads
    let failMetrics = true;
    const { target: tFail } = await openRun((rs) => rs.find((r) => r.status === 'completed')!, {
      prep: (api) => {
        const real = api.runMetrics.bind(api);
        api.runMetrics = (id, ...rest) => (failMetrics ? Promise.reject(new Error('Boom.')) : real(id, ...rest));
      },
    });
    const retries = () => qa<HTMLButtonElement>('button', tFail).filter((b) => b.textContent?.trim() === 'Retry');
    await until(() => retries().length > 0 && q('#logs .line', tFail), 'error and log');
    expect([
      retries().length, tFail.textContent?.match(/Boom\./g)?.length, tFail.textContent?.includes('Could not load the log'),
      q('#samples', tFail)?.textContent?.includes("Samples show once the run's metrics load."),
      q('#per-class', tFail)?.textContent?.includes("Per-class results show once the run's metrics load."),
    ]).toEqual([1, 1, false, true, true]);
    failMetrics = false;
    retries()[0]!.click();
    await until(() => q('#per-class tbody tr', tFail), 'reloaded');
    expect(retries()).toHaveLength(0);
  });

  it('handles removed dataset (static and live)', async () => {
    // Removed dataset keeps recorded name/classes without dead links
    const apiGone = new MockApi('normal', 0);
    const doneShapes = (await apiGone.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    expect(doneShapes.dataset).toEqual({ name: 'shapes', classes: ['circle', 'square', 'triangle'] });
    await apiGone.deleteDataset('ds_shapes');
    const { target: tGone } = openRoute(`/runs/${doneShapes.id}`, () => <Run />, { api: apiGone, syncHistory: false });
    await until(() => q('#samples .gone', tGone) && q('#per-class tbody tr', tGone), 'removed dataset loaded');
    expect([
      q('.run-meta', tGone)?.textContent?.includes('shapes (removed)'), q('.run-meta a[href^="#/datasets/"]', tGone),
      q('#samples .gone', tGone)?.textContent?.includes('The dataset was removed'),
      qa('#samples button', tGone).some((b) => b.textContent?.trim() === 'Retry'),
      qa('#per-class tbody tr', tGone).map((r) => q('td', r)?.textContent?.trim()).sort(),
      q('#samples', tGone)?.textContent?.includes('Validation samples'),
      q('#chart-map-title', tGone)?.firstChild?.textContent?.trim(), tGone.textContent?.includes('Evaluation'),
    ]).toEqual([true, null, true, false, ['circle', 'square', 'triangle'], true, 'Validation mAP', false]);

    // Live dataset removal while open
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { api: apiLive, target: tLive } = await openRun((rs) => rs.find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!, { ready: '.run-meta a[href^="#/datasets/"]' });
    expect(q('.run-meta', tLive)?.textContent).not.toContain('(removed)');
    await apiLive.deleteDataset('ds_shapes');
    await tickFake(5000);
    await until(() => q('.run-meta', tLive)?.textContent?.includes('shapes (removed)'), 'live removed');
    expect(q('.run-meta a[href^="#/datasets/"]', tLive)).toBeNull();
  });

  it('handles never-trained, interrupted, and first-epoch stopped runs', async () => {
    const failed = { status: 'failed', error_code: 'data_error', error: "dataset folder 'D:/gone' not found" } as const;
    const { run, target } = await openNever(failed);
    const txt = target.textContent ?? '';
    expect([
      q('.metrics', target)?.textContent?.trim(), txt.includes('Waiting for the first'), txt.includes('after the first epoch'),
      /mosaic/i.test(q('.metrics', target)?.textContent ?? ''), q('#samples', target), q('#per-class', target), Boolean(q('#logs', target)),
      txt.includes('Failed before training started'), txt.includes(`The files of dataset ${run.dataset?.name ?? 'this run'} are missing or could not be read.`), txt.includes('during training'),
    ]).toEqual(['No metrics: it ended before its first training step.', false, false, false, null, null, true, true, true, false]);

    const { target: tInt } = await openNever({ status: 'stopped', error_code: 'interrupted', error: null, started: null, finished: '2026-11-11T10:00:00Z' });
    expect([tInt.textContent?.includes('Interrupted: the server stopped before it started'), tInt.textContent?.includes('Waiting for the first'), q('#samples', tInt)]).toEqual([true, false, null]);

    const step: Step = { epoch: 1, step: 1, lr: 0, loss: { box: 4, cls: 6, dfl: 2.5, total: 12.5 }, imgs_per_s: 2, eta_s: 0, steps_per_epoch: 100, epochs: 10 };
    const { target: tStop } = await openNever({ status: 'stopped', error: null, epoch: 0, step: 1, steps_per_epoch: 100, epochs: 10 }, [step], '');
    await until(() => (q('.metrics', tStop)?.textContent ?? '').includes('12.5'), 'first-epoch step');
    const stopTxt = tStop.textContent ?? '';
    expect([stopTxt.includes('Stopped during its first epoch'), stopTxt.includes('not validated'), stopTxt.includes('No samples: it ended before its first validation.')]).toEqual([true, true, true]);
    for (const s of ['Waiting for the first', 'after the first epoch', 'appear after the first validation']) expect(stopTxt).not.toContain(s);
  });

  it('controls failed-run Check dataset link visibility', async () => {
    const failed = { status: 'failed', error_code: 'data_error', error: "dataset folder 'D:/gone' not found" } as const;
    // Check dataset link: kept while loading / 503, withdrawn when dataset gone
    const check = (t: HTMLElement) => qa<HTMLElement>('.c-acts a', t).find((a) => a.textContent?.trim() === 'Check dataset');
    const held = deferred();
    let reads = 0;
    const { run: rH, target: tH } = await openNever(failed, [], '.c-acts', (api) => {
      const ds = api.datasets.bind(api); api.datasets = async () => (reads++, await held.promise, ds());
    });
    expect(check(tH)!.getAttribute('href')).toBe(`#/datasets/${rH.config.dataset_id}`);
    held.resolve(); await until(() => reads >= 1, 'datasets read'); await held.promise; flushSync();
    expect(check(tH)!.getAttribute('href')).toBe(`#/datasets/${rH.config.dataset_id}`);

    const { target: tRemoved } = await openNever(failed, [], '.c-acts', (api) => { api.datasets = async () => []; });
    await until(() => !check(tRemoved), 'Check dataset withdrawn');

    let errReads = 0;
    const { target: tErr } = await openNever(failed, [], '.c-acts', (api) => {
      api.datasets = async () => { errReads++; throw new ApiError(503, 'unavailable', 'The server is busy.'); };
    });
    await until(() => errReads >= 1, 'failed read'); flushSync();
    expect(check(tErr)).toBeDefined();
  });

  it('stops through LiveRun and gates/deduplicates Resume in palette', async () => {
    const stopSpy = vi.spyOn(LiveRun.prototype, 'stop');
    const { target: tRun } = await openRun((rs) => rs.find((r) => r.status === 'running')!, { ready: 'button[aria-label="More run actions"]' });
    await triggerStop(tRun);
    await until(() => stopSpy.mock.calls.length > 0 && !findByText(document, 'Stop run', 'dialog[open] button'), 'stop done');

    // Resume command gating & in-flight deduplication
    const { api: sApi, run: stopped } = await openRun((rs) => rs.find((r) => r.status === 'stopped')!, { ready: 'button[aria-label="More run actions"]' });
    const hasResume = () => pageCommandList.items.some((x) => x.id === 'run-resume');
    await until(() => pageCommandList.items.length > 0, 'commands');
    expect(hasResume()).toBe(false);
    hub.mode = 'live'; hub.serverMock = false; await until(hasResume, 'Resume');
    hub.serverMock = true; flushSync(); expect(hasResume()).toBe(false);
    hub.serverMock = null; flushSync(); expect(hasResume()).toBe(true);
    const gate = deferred<typeof stopped>();
    const resumeSpy = vi.spyOn(sApi, 'resumeRun').mockReturnValue(gate.promise);
    const cmd = pageCommandList.items.find((x) => x.id === 'run-resume')!;
    cmd.run(); cmd.run(); flushSync();
    expect(resumeSpy).toHaveBeenCalledTimes(1);
    gate.resolve({ ...stopped, status: 'running' });
    await Promise.resolve(); await Promise.resolve();
  });

  it.each([
    ['the command itself', undefined, 'folo train --data d'],
    ['that it does not repeat the run', 'folo-n is not the file this run used.', 'This command does not repeat the run exactly. The Config panel says why.'],
  ])('copies the command from the palette and shows %s', async (_, warning, said) => {
    const write = stubClipboard(), ok = vi.spyOn(toast, 'success');
    await openRun((rs) => rs.find((r) => r.status === 'completed')!, { prep: (api) => { api.runCli = async () => ({ cli: 'folo train --data d', argv: ['folo', 'train', '--data', 'd'], warning }); } });
    (await until(() => pageCommandList.items.find((c) => c.id === 'run-copy-cli'), 'copy command')).run();
    await vi.waitFor(() => expect(ok).toHaveBeenLastCalledWith('Copied CLI command', said));
    expect(write).toHaveBeenLastCalledWith('folo train --data d');
  });

  it('isolates Stop dialog and finished-epoch toast across navigation', async () => {
    // Stop dialog resets on navigation and ignores late errors
    const { api: nApi, target: tNav } = await openRun((rs) => rs.find((r) => r.status === 'running')!, { ready: 'button[aria-label="More run actions"]' });
    const other = (await nApi.runs()).find((r) => r.status === 'completed')!;
    const errGate = deferred<never>();
    vi.spyOn(nApi, 'stopRun').mockReturnValue(errGate.promise);
    await triggerStop(tNav);
    router.route = parse(`#/runs/${other.id}`);
    await until(() => tNav.textContent?.includes(other.name), 'other run');
    expect(q('dialog[open]')).toBeNull();
    errGate.reject(new Error('network down'));
    await settle();
    expect(q('dialog[open]')).toBeNull();

    // Pre-stop finished-epoch count preserved when stopping response arrives after navigation
    const epApi = new MockApi('normal', 0);
    const runs = await epApi.runs();
    const running = runs.find((r) => r.status === 'running')!, done = runs.find((r) => r.status === 'completed')!;
    const [realRun, realMetrics] = [epApi.run.bind(epApi), epApi.runMetrics.bind(epApi)];
    vi.spyOn(epApi, 'run').mockImplementation(async (id) => (id === running.id ? { ...(await realRun(id)), epoch: 1 } : realRun(id)));
    vi.spyOn(epApi, 'runMetrics').mockImplementation(async (id, ...rest) => (id === running.id ? { ...(await realMetrics(id, ...rest)), epochs: [] } : realMetrics(id, ...rest)));
    const stopGate = deferred<typeof running>();
    vi.spyOn(epApi, 'stopRun').mockReturnValue(stopGate.promise);
    const { target: tEp } = openRoute(`/runs/${running.id}`, () => <Run />, { api: epApi, syncHistory: false });
    await triggerStop(tEp);
    router.route = parse(`#/runs/${done.id}`);
    await until(() => tEp.textContent?.includes(done.name), 'other run');
    const infoSpy = vi.spyOn(toast, 'info');
    stopGate.resolve({ ...running, status: 'stopping', epoch: 1 });
    await settle();
    const msg = infoSpy.mock.calls.map((a) => a.join(' ')).join(' ');
    expect([msg.includes(`Stopping ${running.name}`), msg.includes('No epoch had finished yet'), msg.includes('checkpoint from epoch 1')]).toEqual([true, true, false]);
  });
});

describe('Run layout, reading order, and queued expectations', () => {
  it('orders completed actions and preserves CSS reading order', async () => {
    const src = readSource('src/routes/Run.tsx'), css = src.slice(src.lastIndexOf('css`'));
    for (const rule of css.matchAll(/\[data-part='(\w+)'\]\s*\{([^}]*)\}/g)) expect(rule[2]).not.toMatch(/(^|[\s;])order\s*:|grid-(area|column|row-start)\s*:/);
    expect(css).toMatch(/@media \(min-width: 1024px\) \{\s*\.detail \{\s*grid-template-columns: minmax\(0, 2fr\) minmax\(0, 1fr\);/);
    expect(css).not.toMatch(/grid-auto-flow/);

    const { run, target } = await openRun((rs) => rs.find((r) => r.status === 'completed' && r.model_id && (r.best?.map50_95 ?? 0) > 0)!, { tier: 'wide', ready: '#chart-map .legend' });
    const primary = q<HTMLAnchorElement>(`header a[href="#/models/${run.model_id}"]`, target);
    expect([
      target.textContent?.includes('Completed in'), primary?.textContent?.trim(), primary?.className.includes('primary'),
      headerButtons(target).includes('Try in Playground'), headerButtons(target).includes('Compare'),
      q('.title-line h1', target)?.textContent?.trim(), q('.title-line .badge-slot', target)?.textContent?.includes('Completed'),
      q('#config .run-id', target)?.textContent, qa('.run-chart', target).map((p) => p.id),
    ]).toEqual([false, 'Open model', true, true, true, run.name, true, run.id, ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']]);

    click(q<HTMLButtonElement>('header .wide-only button[aria-label="More run actions"]', target)!);
    const items = qa<HTMLElement>('[role="menuitem"]'), labels = items.map((e) => e.textContent?.trim());
    const [cloneIdx, delIdx] = [labels.indexOf('New run like this'), labels.indexOf('Delete run')];
    expect([cloneIdx >= 0 && cloneIdx < delIdx, items[cloneIdx]!.getAttribute('href'), pageCommandList.items.some((c) => c.id === 'run-clone' && c.label === 'New run like this')]).toEqual([
      true, `#/runs/new?from=${run.id}`, true,
    ]);

    const { target: t0 } = await openRun((rs) => rs.find((r) => r.status === 'completed' && r.model_id)!, { tier: 'wide', change: { best: { epoch: 1, map50_95: 0 } }, nothing: true, ready: '#chart-map .legend' });
    expect([headerButtons(t0).includes('Open model'), headerButtons(t0).includes('Try in Playground')]).toEqual([true, false]);
    click(q<HTMLButtonElement>('header button[aria-label="More run actions"]', t0)!);
    expect(qa('[role="menuitem"]').map((e) => e.textContent?.trim())).toContain('Try in Playground');
  });

  it('keeps sample and metric sections accessible on phones and tablets', async () => {
    const { target: tP } = await openRun((rs) => rs.find((r) => r.status === 'completed')!, { tier: 'phone', ready: '#chart-map .legend' });
    const tabs = qa('.phone-pick [role=tab]', tP).map((t) => t.textContent?.trim());
    expect([tabs.slice(0, 4), tabs.includes('Logs'), tabs.includes('Config'), qa('.metrics .run-chart', tP).map((p) => p.id), Boolean(q('[data-part="pr"] #chart-pr', tP)), Boolean(q('[data-part="lr"] #chart-lr', tP)), q('.detail', tP)?.getAttribute('data-show')])
      .toEqual([['P / R', 'LR', 'Samples', 'Classes'], true, true, ['chart-map', 'chart-loss'], true, true, 'samples']);
    click(btn(tP, 'P / R', '.phone-pick [role=tab]'));
    expect(q('.detail', tP)?.getAttribute('data-show')).toBe('pr');

    const { target: tT } = await openRun((rs) => rs.find((r) => r.status === 'completed')!, { tier: 'tablet', ready: '#chart-map .legend' });
    const detail = q('.detail', tT)!;
    expect([detail.getAttribute('role'), detail.getAttribute('aria-labelledby'), qa('[data-part]', detail).map((p) => p.getAttribute('data-part')), qa('.metrics .run-chart', tT).map((p) => p.id)])
      .toEqual([null, null, ['samples', 'classes', 'logs', 'config'], ['chart-map', 'chart-loss', 'chart-pr', 'chart-lr']]);
  });

  it('explains which samples and per-class metrics will be available for queued runs', async () => {
    const { run: qRun, target: tQ } = await openRun((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { tier: 'wide', ready: '.waiting #config' });
    expect(q('.waiting #config .run-id', tQ)?.textContent).toBe(qRun.id);
    for (const [splits, hasVal] of [[{ train: 10, val: 2, test: 0 }, true], [{ train: 10 }, false], [null, false]] as const) {
      const { target: t } = await openRun((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { tier: 'wide', ready: '.waiting #later', splits });
      const line = await until(() => qa('#later li', t).map((li) => li.textContent ?? '').find((x) => x.includes('Predictions') && x.includes('up to 16')), 'samples line');
      expect(line.includes('validation')).toBe(hasVal);
    }
    for (const [classes, want] of [[['pill'], 'AP for its one class'], [['pill', 'capsule'], 'AP for each of 2 classes']] as [string[], string][]) {
      const { target: t } = await openRun((rs) => rs.find((r) => r.status === 'queued' && !r.cloud)!, { tier: 'wide', ready: '.waiting #later', classes });
      const line = await until(() => {
        const text = qa('#later li', t).find((l) => q('.l-name', l)?.textContent === 'Per class')?.querySelector('.l-what')?.textContent ?? '';
        return text.includes('AP for') ? text : null;
      }, 'per-class line');
      expect(line).toBe(want);
    }
  });

  it.each(['wide', 'tablet', 'phone'] as const)('keeps reading order on %s for local and cloud runs', async (tier) => {
    const READ = ['samples', 'classes', 'logs', 'cloud', 'config'];
    for (const cloud of [false, true]) {
      const { target } = await openRun((rs) => rs.find((r) => (cloud ? !!r.cloud : !r.cloud) && r.status === 'completed')!, { tier, ready: '#chart-map .legend' });
      if (cloud) await until(() => q('[data-part="cloud"]', target), 'cloud panel');
      const seen = qa('.detail > [data-part]', target).map((p) => p.getAttribute('data-part'));
      expect(seen).toEqual([...(tier === 'phone' ? ['pr', 'lr'] : []), ...READ.filter((p) => cloud || p !== 'cloud')]);
      if (tier === 'phone') expect(qa('.phone-pick [role=tab]', target).map((t) => t.id.replace('run-sec-', ''))).toEqual(seen);
      for (const id of ['per-class', 'config']) expect(document.getElementById(q(`.detail section#${id}`, target)!.getAttribute('aria-labelledby')!)?.textContent).toBeTruthy();
    }
  });
});

describe('Run watched to completion while final results arrive (#327)', () => {
  async function watch() {
    const af = stubAnimationFrames(), api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed')!;
    const mh = await api.runMetrics(done.id);
    const steps: Step[] = [1, 2, 3, 4].map((n) => ({ ...mh.steps[n - 1]!, epoch: 1, step: n, steps_per_epoch: 4, epochs: 1 }));
    const epoch: Epoch = { ...mh.epochs[0]!, epoch: 1 };
    let server: RunT = { ...done, status: 'queued', epochs: 1, epoch: 0, step: 0, steps_per_epoch: 0, best: null, model_id: null, started: null, finished: null, queue_position: 1, eta_s: null };
    let metrics: () => Promise<RunMetrics> = () => Promise.resolve({ steps: [], epochs: [] });
    let handlers: RunEventHandlers = {};
    api.run = async () => server; api.runMetrics = () => metrics(); api.runLogs = async () => ({ lines: [] });
    api.runEvents = (_id, h) => ((handlers = h), () => {});
    const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false, flush: false });
    const wait = (cond: () => boolean) => until(() => (af.runFrames(), flushSync(), cond()), 'run state');
    await wait(() => !!q('.waiting', target));
    const end = (status: 'completed' | 'failed', validated: boolean) => {
      server = { ...server, status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4 };
      handlers.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 1 });
      for (const s of steps) handlers.step?.(s);
      af.runFrames(); flushSync();
      if (validated) handlers.epoch?.(epoch);
      server = status === 'completed'
        ? { ...server, status, step: 4, epoch: 1, best: { epoch: 1, map50_95: epoch.val.map50_95 }, model_id: done.model_id, finished: '2026-11-19T07:53:26Z', eta_s: null }
        : { ...server, status, step: 4, epoch: 1, error: 'boom', finished: '2026-11-19T07:53:26Z', eta_s: null };
      handlers.status?.({ status, error: status === 'failed' ? 'boom' : null });
      flushSync();
    };
    return { target, steps, epoch, end, wait, text: () => target.textContent ?? '', answer: (m: () => Promise<RunMetrics>) => (metrics = m), stream: () => handlers, serve: (r: Partial<RunT>) => (server = { ...server, ...r }) };
  }

  it('keeps streamed epoch and holds loading on missed history until final results arrive', async () => {
    // 1. Stream delivered epoch before final history
    const w1 = await watch(), final1 = deferred<RunMetrics>();
    w1.answer(() => final1.promise); w1.end('completed', true);
    expect([w1.text().includes('Completed'), NEVER.test(w1.text()), q('#chart-map', w1.target)?.textContent?.includes('Latest · ep 1'), q('#per-class', w1.target)?.textContent?.includes('epoch 1')]).toEqual([true, false, true, true]);
    final1.resolve({ steps: w1.steps, epochs: [w1.epoch] });
    await w1.wait(() => w1.text().includes('Latest (epoch 1)'));
    expect(w1.text()).not.toMatch(NEVER);

    // 2. Missed epoch held as loading until final history resolves
    const w2 = await watch(), final2 = deferred<RunMetrics>();
    w2.answer(() => final2.promise); w2.end('completed', false);
    expect([NEVER.test(w2.text()), w2.text().includes('Waiting for the first validation'), w2.text().includes('appear after the first validation'), [q('#chart-map .cs', w2.target), q('#per-class .sk', w2.target), q('#samples .cell-sk', w2.target)].every(Boolean)]).toEqual([false, false, false, true]);
    final2.resolve({ steps: w2.steps, epochs: [w2.epoch] });
    await w2.wait(() => (q('#chart-map', w2.target)?.textContent ?? '').includes('Latest · ep 1'));
    expect([NEVER.test(w2.text()), q('#per-class .sk', w2.target), q('#chart-map .cs', w2.target)]).toEqual([false, null, null]);
  });

  it('holds loading on lagging reconnect history, shows Retry on error, and reports unvalidated failure', async () => {
    // 3. Reconnect with lagging single & multi-epoch history
    const w3 = await watch(), h3 = w3.stream();
    w3.serve({ status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4 });
    h3.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 1 });
    for (const s of w3.steps) h3.step?.(s);
    w3.serve({ status: 'completed', step: 4, epoch: 1, best: { epoch: 1, map50_95: w3.epoch.val.map50_95 }, finished: '2026-11-19T07:53:26Z', eta_s: null });
    let asked = 0;
    w3.answer(() => Promise.resolve({ steps: w3.steps, epochs: asked++ ? [w3.epoch] : [] }));
    h3.reconnect?.();
    await w3.wait(() => w3.text().includes('Completed'));
    expect([NEVER.test(w3.text()), Boolean(q('#per-class .sk', w3.target))]).toEqual([false, true]);
    await w3.wait(() => (q('#chart-map', w3.target)?.textContent ?? '').includes('Latest · ep 1'));
    expect(w3.text()).not.toMatch(NEVER);

    const w4 = await watch(), h4 = w4.stream();
    const all = [1, 2, 3].map((ep, i) => ({ ...w4.epoch, epoch: ep, val: { ...w4.epoch.val, map50_95: [0.12, 0.4, 0.72][i]! } }));
    w4.serve({ status: 'running', queue_position: null, started: '2026-11-19T07:53:25Z', steps_per_epoch: 4, epochs: 3 });
    h4.status?.({ status: 'running', error: null, steps_per_epoch: 4, epochs: 3 });
    w4.serve({ status: 'completed', step: 12, epoch: 3, best: { epoch: 3, map50_95: 0.72 }, finished: '2026-11-19T07:53:26Z', eta_s: null });
    const rest = deferred<RunMetrics>();
    let asked2 = 0;
    w4.answer(() => (asked2++ ? rest.promise : Promise.resolve({ steps: w4.steps, epochs: all.slice(0, 1) })));
    h4.reconnect?.();
    await w4.wait(() => w4.text().includes('Completed') && asked2 === 1);
    const kpis = () => q('.kpis', w4.target)?.textContent ?? '';
    expect([kpis().includes('· final'), kpis().includes('0.120'), [q('#chart-map .cs', w4.target), q('#per-class .sk', w4.target), q('#samples .cell-sk', w4.target)].every(Boolean)]).toEqual([false, false, true]);
    await w4.wait(() => asked2 === 2);
    rest.resolve({ steps: w4.steps, epochs: all });
    await w4.wait(() => kpis().includes('mAP50-95 · final'));
    expect([kpis().includes('0.720'), q('#chart-map', w4.target)?.textContent?.includes('Latest · ep 3'), q('#per-class .sk', w4.target)]).toEqual([true, true, null]);

    // 4. Final history failure shows Retry; truly failed before validation says so
    const w5 = await watch();
    w5.answer(() => Promise.reject(new Error('Boom.'))); w5.end('completed', false);
    await w5.wait(() => w5.text().includes("Could not load this run's metrics"));
    expect([NEVER.test(w5.text()), qa('button', w5.target).filter((b) => b.textContent?.trim() === 'Retry').length]).toEqual([false, 1]);

    const w6 = await watch();
    w6.answer(() => Promise.resolve({ steps: w6.steps, epochs: [] })); w6.end('failed', false);
    await w6.wait(() => (q('#samples', w6.target)?.textContent ?? '').includes('No samples: it ended before its first validation.'));
    expect([q('.kpis', w6.target)?.textContent?.includes('not validated'), q('#per-class', w6.target)?.textContent?.includes('No per-class results: it ended before its first validation.')]).toEqual([true, true]);
  });
});

describe('Runs list: table geometry, URL sync, selection cap, menus, and queue/cloud phases', () => {
  const open = (path = '/runs', api: Scenario | MockApi = 'normal') => openRoute(path, () => <Runs />, { api });
  const waitTable = (t: HTMLElement, ready: (el: HTMLTableElement) => boolean, what: string) =>
    until(() => { const el = q<HTMLTableElement>('table.runs', t); return el && ready(el) ? el : null; }, what);
  const rowIds = (t: HTMLElement) => qa<HTMLElement>('table.runs tbody tr[data-id]', t).map((r) => r.dataset.id!);
  const waitRows = (t: HTMLElement) => until(() => (rowIds(t).length ? rowIds(t) : null), 'rows');
  const DROPS: [number, string, string[]][] = [[1139, 'cq-trend', ['Trend']], [1023, 'cq-dur', ['Duration']], [927, 'cq-created', ['Created']], [831, 'cq-ctx', ['Architecture', 'Dataset']]];

  it('holds durations, sort order and total at the last successful Runs poll until Retry succeeds', async () => {
    vi.useFakeTimers();
    const media = stubMatchMedia(false), api = new MockApi('normal', 0), seed = await api.runs(), ago = (s: number) => new Date(Date.now() - s * 1000).toISOString();
    const live = { ...seed.find((r) => r.status === 'running')!, started: ago(40), paused_s: 10, created: ago(60) };
    const done = { ...seed.find((r) => r.status === 'completed')!, started: ago(120), finished: ago(60) }, list = [live, done], retry = deferred<RunT[]>();
    const reads = vi.spyOn(api, 'runs').mockResolvedValueOnce(list).mockResolvedValueOnce(list).mockRejectedValue(new Error('down'));
    const { target } = open('/runs?sort=duration&dir=desc', api);
    await tickFake(3000);
    const durations = () => qa('td.cq-dur', target).map(textOf), total = () => textOf(q('header .wide-only', target));
    expect([durations(), q('.callout', target)]).toEqual([['1m 00s', '33s'], null]);
    await tickFake(3000); expect(textOf(q('.callout', target))).toContain('seconds ago');
    await tickFake(125_000);
    expect([
      textOf(q('.callout', target)).includes('2m ago'), rowIds(target), durations(), total().includes('1m 33s of training'),
      textOf(q('.badge.running.held', target)), q('.badge.completed.held, .prog .accent', target), textOf(q('tr:last-child time', target)),
    ]).toEqual([true, [done.id, live.id], ['1m 00s', '33s'], true, 'Last known: Running', null, '3m ago']);

    media.setPhone(true);
    expect([textOf(q('.rows .running.held', target)), textOf(q('.rows li:last-child .r-meta', target)).includes('Last known: Running'), Boolean(q('.r-prog.held', target))]).toEqual(['Last known: Running', true, true]);
    reads.mockReturnValueOnce(retry.promise); click(btn(target, 'Retry')); await tickFake(100); expect(q('.callout', target)).toBeTruthy();
    retry.resolve(list); await tickFake(); expect(q('.callout, .badge.held, .r-prog.held', target)).toBeNull();
    media.setPhone(false);
    expect([rowIds(target), durations(), total().includes('3m 41s of training'), Boolean(q('.prog .accent', target))]).toEqual([[live.id, done.id], ['2m 41s', '1m 00s'], true, true]);
  });

  it('keeps the last Runs snapshot held after health recovers until a list response commits', async () => {
    vi.useFakeTimers();
    const reach = new Reach(), api = new MockApi('normal', 0), list = (await api.runs()).filter((r) => r.status === 'running');
    reach.reset(async () => { throw new Error('offline'); });
    vi.spyOn(hub, 'offline', 'get').mockImplementation(() => reach.offline);
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => reach.back);
    const reads = vi.spyOn(api, 'runs').mockResolvedValue(list), { target } = open('/runs', api);
    await tickFake(24_000);
    const elapsed = () => textOf(q('td.cq-dur', target)), before = elapsed(), pending = deferred<RunT[]>(), recovery = deferred<RunT[]>();
    reads.mockReturnValueOnce(pending.promise).mockReturnValueOnce(recovery.promise);
    await tickFake(3000); await reach.suspect(); flushSync(); expect(q('.callout', target)).toBeTruthy();
    reach.ok(); await tickFake(3000); // Health is back and the wall clock ticked, but neither read has answered.
    expect([hub.offline, textOf(q('.callout', target)).includes('Runs not refreshing'), textOf(q('.badge.running.held', target)), q('.prog .accent', target), elapsed()]).toEqual([false, true, 'Last known: Running', null, before]);
    recovery.resolve(list); await tickFake();
    expect([q('.callout, .badge.held', target), Boolean(q('.prog .accent', target)), elapsed() !== before]).toEqual([null, true, true]);
  });

  it('times out hung Runs reads, resumes polling and ignores a late answer', async () => {
    vi.useFakeTimers();
    const api = new MockApi('normal', 0), list = await api.runs(), stalled = deferred<RunT[]>();
    const reads = vi.spyOn(api, 'runs').mockResolvedValueOnce(list).mockReturnValueOnce(stalled.promise).mockResolvedValue(list);
    const { target } = open('/runs', api);
    await tickFake(13_000);
    expect([reads.mock.calls.length, textOf(q('.callout', target)).includes('Runs not refreshing'), qa('.badge.held', target).length]).toEqual([2, true, 3]);
    await tickFake(2000); expect([reads.mock.calls.length, q('.callout, .badge.held', target)]).toEqual([3, null]);
    stalled.resolve([]); await tickFake(); expect(rowIds(target)).toHaveLength(list.length);
  });

  function expectSameColumns(table: HTMLTableElement) {
    const rules: [number, string][] = [];
    for (const m of readSource('src/routes/Runs.tsx').matchAll(/@container \(max-width: (\d+)px\) \{\s*\.runs :global\(\.(cq-[\w-]+)\) \{([^}]*)\}/g)) {
      expect(m[3]!.trim(), `the declaration under ${m[1]} px`).toBe('display: none;');
      rules.push([Number(m[1]), m[2]!]);
    }
    expect(rules).toEqual(DROPS.map(([w, c]) => [w, c]));
    const cq = (el: Element) => [...el.classList].find((c) => c.startsWith('cq-')), span = (el: Element) => Number(el.getAttribute('colspan') ?? 1);
    const heads = qa('thead th', table), rows = qa('tbody tr', table).map((tr) => [...tr.children]).filter((cells) => cells.every((td) => span(td) === 1));
    expect(rows.length, 'rows').toBeGreaterThan(0);
    for (const [, c, names] of DROPS) expect(heads.filter((th) => cq(th) === c).map((th) => th.textContent?.trim())).toEqual(names);
    for (const cells of rows) expect(cells.length).toBe(heads.length);
    const all = heads.map((th) => th.textContent?.trim());
    for (const width of [1140, ...DROPS.flatMap(([w]) => [w + 1, w])]) {
      const hidden = new Set(DROPS.filter(([w]) => width <= w).map(([, c]) => c)), visible = (el: Element) => !hidden.has(cq(el) ?? '');
      const gone = DROPS.filter(([w]) => width <= w).flatMap(([, , names]) => names);
      expect(heads.filter(visible).map((th) => th.textContent?.trim()), `heads at ${width} px`).toEqual(all.filter((h) => !gone.includes(h!)));
      for (const cells of rows) expect(cells.map(visible), `cells at ${width} px`).toEqual(heads.map(visible));
    }
  }

  it.each(['finished', 'stopped', 'constructor'])('treats invalid ?status=%s as no filter', async (status) => {
    const { target, api } = open(`/runs?status=${status}`);
    expect((await waitRows(target)).length).toBe((await api.runs()).length);
  });

  it('keeps column parity loaded/loading, disables toolbar on empty/error, aligns checkbox selection, and renders UNIFIED §4 columns + facts', async () => {
    const api = new MockApi('normal', 0), runsList = await api.runs(), done = runsList.find((r) => r.status === 'completed' && r.best && r.dataset)!;
    const { target } = open('/runs', api);
    const loaded = await waitTable(target, (t) => !!q(`tr[data-id="${done.id}"] .cell-cut`, t)?.textContent?.includes(done.dataset!.name), 'the rows');
    expectSameColumns(loaded);
    expect([looseHeaders(loaded), qa('thead th', loaded).map((th) => th.textContent?.trim())]).toEqual([['Run'], ['Select for comparison', 'Run', 'Architecture', 'Dataset', 'Status', 'Progress', 'Best mAP50-95', 'Trend', 'Duration', 'Created', 'Actions']]);
    const cells = [...q(`tr[data-id="${done.id}"]`, loaded)!.children], arch = q('.ident', cells[2]!)!;
    expect([arch.textContent, arch.classList.contains('mono'), cells[5]!.textContent?.includes(`${done.epoch} / ${done.epochs}`), cells[6]!.getAttribute('title'), /^(From |From scratch)/.test(cells[2]!.getAttribute('title') ?? '')]).toEqual([done.config.arch, false, true, `Best at epoch ${done.best!.epoch}`, true]);
    await until(() => q('header .sub', target)?.textContent?.includes(`${runsList.length} runs`), 'header facts');
    const wide = q('header .sub.wide-only', target)!.textContent!.trim();
    expect([wide.split(' · ').length > 2, wide.includes('of training'), q('header .sub.phone-only', target)!.textContent!.trim(), q('.list-foot', target)]).toEqual([true, true, wide.split(' · ').slice(0, 2).join(' · '), null]);

    setViewportWidth(820);
    const shown = (el: Element) => getComputedStyle(el).display !== 'none', heads = () => qa('thead th', loaded).filter(shown).map((th) => th.textContent?.trim()), before = heads();
    expect([before[0], loaded.classList.contains('pickable'), loaded.classList.contains('picking'), readSource('src/routes/Runs.tsx').includes('.runs tbody tr:is(:hover, :focus-within, .on) .check input')]).toEqual(['Select for comparison', false, false, true]);
    const go = vi.spyOn(router, 'go'), label = q<HTMLLabelElement>('tbody tr[data-row] .check label', loaded)!;
    click(label); const id = label.closest('tr')!.dataset.id!;
    expect([go.mock.calls, label.closest('tr')!.classList.contains('on'), loaded.classList.contains('picking')]).toEqual([[[`/runs?sel=${id}`, { replace: true }]], true, true]);
    setViewportWidth(820); expect(heads()).toEqual(before);
    for (const n of tableColumns(loaded).rows) expect(n).toBe(before.length);
    go.mockRestore();

    const { target: tLoad } = open('/runs', 'loading'), skeleton = q<HTMLTableElement>('table.runs', tLoad)!;
    expectSameColumns(skeleton); expect([looseHeaders(skeleton), q<HTMLInputElement>('.list-toolbar .lt-search input', tLoad)!.disabled]).toEqual([['Run'], false]);
    let lastUnmount!: () => void;
    for (const scenario of ['empty', 'error'] as const) {
      const { target: tState, unmount } = open('/runs', scenario); lastUnmount = unmount;
      const frame = await waitTable(tState, (t) => !!q('tr.state', t), `${scenario} state`);
      expect([q('thead', frame), qa('[aria-sort]', frame).length]).toEqual([null, 0]); expectDisabledToolbar(tState);
      if (scenario === 'error') {
        expect(pageMeta.ownsCreate).toBe(true);
        const add = await until(() => qa<HTMLButtonElement>('header button', tState).find((b) => b.textContent?.includes('New run') && b.disabled), 'disabled New run');
        expect(document.getElementById(add.getAttribute('aria-describedby') ?? '')?.textContent).toBeTruthy();
      }
    }
    lastUnmount(); flushSync(); expect(pageMeta.ownsCreate).toBe(false);
  });

  it('syncs ?status/?sort/?q/?sel= across URL/Escape return and enforces 4-run cap tooltip', async () => {
    const { target, api } = open('/runs?status=failed'), all = await api.runs(), failed = all.filter((r) => r.status === 'failed').length;
    expect(failed).toBeGreaterThan(0); await until(() => rowIds(target).length === failed, 'failed rows');
    expect((await until(() => q('.list-foot', target), 'footer')).textContent?.trim()).toBe(`${failed} of ${all.length} runs`);
    const search = q<HTMLInputElement>('.lt-search input', target)!; expect(search.type).toBe('search');
    typeIn(search, 'zzz-no-such-run'); expect(q('.list-foot', target)?.textContent?.trim()).toBe(`0 of ${all.length} runs`);

    const scored = all.filter((r) => r.best).sort((a, b) => b.best!.map50_95 - a.best!.map50_95);
    const { target: tSort } = open(`/runs?sort=map&dir=desc&sel=${scored[0]!.id}`, api); await waitRows(tSort);
    expect([rowIds(tSort).slice(0, scored.length), q('th[aria-sort]', tSort)?.textContent, q('th[aria-sort]', tSort)?.getAttribute('aria-sort'), q<HTMLInputElement>(`tr[data-id="${scored[0]!.id}"] input[type="checkbox"]`, tSort)?.checked]).toEqual([scored.map((r) => r.id), expect.stringContaining('Best mAP50-95'), 'descending', true]);

    const { target: tQ } = open('/runs?q=shapes', api); await waitRows(tQ);
    expect(q<HTMLInputElement>('input[aria-label="Filter runs"]', tQ)?.value).toBe('shapes');
    const go = vi.spyOn(router, 'go'), head = () => qa<HTMLButtonElement>('th button.sort', tQ).find((b) => b.textContent?.includes('Created'))!;
    click(head()); expect(go).toHaveBeenLastCalledWith('/runs?q=shapes&sort=created&dir=asc', { replace: true });
    click(head()); expect(go).toHaveBeenLastCalledWith('/runs?q=shapes', { replace: true }); go.mockRestore();

    const [firstId, secondId] = [all[0]!.id, all[1]!.id], { target: tDup } = open(`/runs?sel=${firstId},${firstId}`, api); await waitRows(tDup);
    const compareEl = () => qa<HTMLElement>('header a, header button', tDup).find((el) => el.textContent?.includes('Compare'))!;
    expect([q('.count', compareEl())?.textContent?.trim(), compareEl().hasAttribute('disabled') || compareEl().getAttribute('aria-disabled') === 'true', q('header .cmp-hint', tDup)?.textContent?.includes('Select one more run to compare')]).toEqual(['1', true, true]);
    click(q<HTMLInputElement>(`tr[data-id="${secondId}"] .check input`, tDup)!);
    expect([q('.count', compareEl())?.textContent?.trim(), compareEl().getAttribute('href'), compareEl().hasAttribute('disabled'), compareEl().getAttribute('aria-disabled')]).toEqual(['2', `#/runs/compare?ids=${firstId},${secondId}`, false, null]);

    const { target: tSel } = open('/runs', api), tbl = await waitTable(tSel, (t) => qa('tbody tr[data-row]', t).length >= 5, 'five rows');
    expect(q('header button[aria-label="Clear selection"]', tSel)).toBeNull();
    const goSel = vi.spyOn(router, 'go').mockImplementation((path) => { history.replaceState(history.state, '', `#${path}`); router.route = parse(location.hash); });
    const boxes = qa<HTMLInputElement>('tbody tr[data-row] .check input', tbl);
    click(boxes[0]!); click(boxes[1]!); expect([goSel.mock.calls.length, goSel.mock.calls.at(-1)]).toEqual([2, [`/runs?sel=${rowIds(tSel)[0]},${rowIds(tSel)[1]}`, { replace: true }]]); goSel.mockRestore();
    click(boxes[2]!); click(boxes[3]!); expect(boxes[4]!.disabled).toBe(true);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const capped = boxes[4]!.closest<HTMLLabelElement>('label.hit')!; capped.dispatchEvent(new Event('pointerenter')); vi.advanceTimersByTime(500);
    expect(document.getElementById('folo-tooltip')?.textContent).toBe('Compare up to 4 runs');
    capped.dispatchEvent(new Event('pointerleave')); vi.advanceTimersByTime(200); vi.useRealTimers();
    const clear = q<HTMLButtonElement>('header button[aria-label="Clear selection"]', tSel)!; clear.focus(); click(clear);
    const searchInput = q('.lt-search input', tSel);
    expect([clear.textContent?.trim(), qa('td.check input:checked', tbl).length, boxes[4]!.disabled, q('header button[aria-label="Clear selection"]', tSel), document.activeElement]).toEqual(['Clear', 0, false, null, searchInput]);

    const first = open(`/runs?sel=${firstId},${secondId}`, api); await waitRows(first.target);
    router.go(`/runs/${firstId}`); first.unmount(); router.go('/runs');
    const ret = mountView(() => <Runs />); await waitRows(ret.target);
    await until(() => location.hash === `#/runs?sel=${firstId},${secondId}` && qa('td.check input:checked', ret.target).length === 2, 'restored selection');
  });

  it('handles ⋯ menus, resumed durations, dataset updates, and phone select-to-compare', async () => {
    const apiM = new MockApi('normal', 0), runs = await apiM.runs(), done = runs.find((r) => r.status === 'completed' && r.model_id && r.dataset)!, running = runs.find((r) => r.status === 'running')!;
    const resumed = { ...done, started: '2026-11-10T18:00:00Z', finished: '2026-11-11T08:30:00Z', paused_s: 14 * 3600 };
    vi.spyOn(apiM, 'runs').mockResolvedValue(runs.map((r) => (r.id === done.id ? resumed : r)));
    const { target: tM } = open('/runs', apiM), row = await until(() => (q(`tr[data-id="${done.id}"] .sub`, tM)?.textContent?.includes(done.dataset!.name) ? q(`tr[data-id="${done.id}"]`, tM) : null), 'done row');
    expect([qa('td', row).map((td) => td.textContent?.trim()).includes(duration(30 * 60)), qa('.sub .truncate', row).find((e) => e.textContent?.trim() === done.dataset!.name)?.getAttribute('title')]).toEqual([true, done.dataset!.name]);
    const doneBtn = q<HTMLButtonElement>(`tr[data-id="${done.id}"] td.act button`, tM)!; click(doneBtn);
    expect(qa('[role="menuitem"]').map((e) => e.textContent?.trim())).toEqual(['Open model', 'Try in Playground', 'Delete run']); click(doneBtn);
    click(q<HTMLButtonElement>(`tr[data-id="${running.id}"] td.act button`, tM)!);
    const items = qa<HTMLElement>('[role="menuitem"]'); expect([items.map((e) => e.textContent?.trim()), items[0]!.getAttribute('href')]).toEqual([['Open run', 'Stop'], `#/runs/${running.id}`]);
    click(items[1]!); expect(q('dialog[open]')?.textContent).toContain(`Stop ${running.name}?`);

    const aRem = new MockApi('normal', 0), doneRem = (await aRem.runs()).find((r) => r.status === 'completed' && r.dataset)!; await aRem.deleteDataset(doneRem.config.dataset_id);
    const { target: tRem } = open('/runs', aRem); await until(() => q(`tr[data-id="${doneRem.id}"]`, tRem)?.textContent?.includes(`${doneRem.dataset!.name} (removed)`), 'removed dataset');
    expect(q('table.runs tbody', tRem)!.textContent).not.toMatch(/ds_/);

    const aNew = new MockApi('normal', 0), allDs = aNew.datasets.bind(aNew); let calls = 0;
    vi.spyOn(aNew, 'datasets').mockImplementation(async (...a) => { const list = await allDs(...a); return calls++ === 0 ? list.filter((d) => d.id !== done.config.dataset_id) : list; });
    const { target: tNew } = open('/runs', aNew), seen: string[] = [];
    await until(() => { const s = q(`tr[data-id="${done.id}"]`, tNew)?.textContent ?? ''; seen.push(s); return calls >= 2 && s.includes(done.dataset!.name); }, 're-read datasets');
    expect([q(`tr[data-id="${done.id}"]`, tNew)?.textContent?.includes('(removed)'), seen.some((t) => t.includes('(removed)'))]).toEqual([false, false]);

    stubMatchMedia(true);
    const { target: tPhone } = open('/runs', apiM), pRow = await until(() => qa<HTMLElement>('.rows li', tPhone).find((l) => q('.name', l)?.textContent?.trim() === done.name && q('.r-meta', l)?.textContent?.includes(done.dataset!.name)), 'phone row');
    expect([q('.name', pRow)?.getAttribute('title'), qa('.r-meta .truncate', pRow).find((e) => e.textContent?.trim() === done.dataset!.name)?.getAttribute('title')]).toEqual([done.name, done.dataset!.name]);

    // Phone select-to-compare bar transitions and wraps cleanly on narrow (320px) screens without squishing .gate.
    click(btn(tPhone, 'Select to compare'));
    const pChecks = qa<HTMLInputElement>('.rows li .r-check input', tPhone);
    click(pChecks[0]!); click(pChecks[1]!);
    const pHead = q('.rows-head', tPhone)!, pCmp = q<HTMLAnchorElement>('.rows-head > .gate a.btn', tPhone)!;
    expect([textOf(btn(pHead, 'Cancel')), textOf(pCmp), textOf(q('.count', pCmp)), pCmp.getAttribute('href'), textOf(q('.col', pHead))]).toEqual(['Cancel', 'Compare2', '2', expect.stringMatching(/^#\/runs\/compare\?ids=[^,]+,[^,]+$/), 'Best mAP50-95']);
    click(btn(pHead, 'Cancel'));
    expect([textOf(btn(tPhone, 'Select to compare')), qa('.rows li .r-check input:checked', tPhone).length]).toEqual(['Select to compare', 0]);
    const runsCss = readSource('src/routes/Runs.tsx');
    expect(runsCss).toMatch(/\.rows-head\s*\{[^}]*flex-wrap:\s*wrap[^}]*min-height:\s*48px/);
    expect(runsCss).toMatch(/\.rows-head\s*>\s*:global\(\.gate\)\s*\{[^}]*flex-shrink:\s*0/);
    expect(runsCss).toMatch(/\.col\s*\{[^}]*white-space:\s*nowrap/);
  });

  it('manages queue order, 409 rollback, feature gating, cloud hand-over phases, wait estimates, and SSE Start-next race', async () => {
    const qRow = (t: HTMLElement, id: string) => q<HTMLTableRowElement>(`table.runs tr[data-id="${id}"]`, t)!;
    const place = (t: HTMLElement, id: string) => q('.place', qRow(t, id))?.textContent?.trim();
    const openMenu = (t: HTMLElement, id: string) => (click(q<HTMLButtonElement>('td.act button', qRow(t, id))!), qa<HTMLButtonElement>('[role="menuitem"]', qRow(t, id)));
    const openQ = async (api = new MockApi('normal', 0), waitBtn = true) => { const res = open('/runs', api); await until(() => q(waitBtn ? 'tr[data-id="run_q7c5"] td.act button' : 'tr[data-id="run_q7c5"]', res.target), 'runs loaded'); return res; };

    const api = new MockApi('normal', 0), { target } = await openQ(api);
    expect([place(target, 'run_q4n2'), place(target, 'run_q7c5'), openMenu(target, 'run_7d1e').map(textOf)]).toEqual(['1st in queue', '2nd in queue', ['Open run', 'Stop']]);
    click(document.body); expect(openMenu(target, 'run_q4n2').map(textOf)).toEqual(['Move down', 'Remove from queue']);
    const q7Menu = openMenu(target, 'run_q7c5'); expect(q7Menu.map(textOf)).toEqual(['Start next', 'Move up', 'Remove from queue']);
    const move = vi.spyOn(api, 'moveRun'), ok = vi.spyOn(toast, 'success');
    click(q7Menu.find((b) => textOf(b) === 'Start next')!); expect([place(target, 'run_q7c5'), place(target, 'run_q4n2')]).toEqual(['1st in queue', '2nd in queue']);
    await until(() => ok.mock.calls.length > 0, 'success toast');
    expect(ok).toHaveBeenCalledWith('fasteners-m starts next', 'When fasteners-s finishes.'); expect(move).toHaveBeenCalledWith('run_q7c5', { action: 'start' });
    expect(Object.fromEntries((await api.runs()).filter((r) => r.queue_position).map((r) => [r.id, r.queue_position]))).toEqual({ run_q7c5: 1, run_q4n2: 2 });

    const api2 = new MockApi('normal', 0), { target: t2 } = await openQ(api2), gate = deferred<never>();
    vi.spyOn(api2, 'moveRun').mockReturnValue(gate.promise); const info = vi.spyOn(toast, 'info');
    click(openMenu(t2, 'run_q7c5').find((b) => textOf(b) === 'Move up')!); expect(place(t2, 'run_q7c5')).toBe('1st in queue');
    gate.reject(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is running, not waiting in the queue"));
    await until(() => place(t2, 'run_q7c5') === '2nd in queue', 'rolled back'); expect(info).toHaveBeenCalledWith('It already started', 'fasteners-m left the queue before the move.');

    const apiNoQ = new MockApi('normal', 0); vi.spyOn(apiNoQ, 'system').mockResolvedValue({ cpu: { name: 'cpu', threads: 1, util: 0 }, memory: { used_bytes: 0, total_bytes: 1 }, gpus: [], features: [] });
    const { target: tNoQ } = await openQ(apiNoQ, false); await new Promise((r) => setTimeout(r, 20)); flushSync();
    expect([qa('td.act button[aria-label^="Queue actions"]', tNoQ).length, openMenu(tNoQ, 'run_q7c5').map(textOf), place(tNoQ, 'run_q7c5')]).toEqual([0, ['Open run', 'Remove from queue'], undefined]);

    const apiC = new MockApi('cloud-upload', 0), listC = apiC.runs.bind(apiC);
    vi.spyOn(apiC, 'runs').mockImplementation(async () => (await listC()).map((r) => (r.id === 'run_c9e4' ? { ...r, queue_position: 3 } : r)));
    const { target: tC } = await openQ(apiC), badge = q('.badge', qRow(tC, 'run_c9e4'))!;
    expect([badge.textContent?.trim(), badge.classList.contains('queued'), place(tC, 'run_c9e4'), openMenu(tC, 'run_c9e4').map(textOf)]).toEqual(['Uploading data', true, undefined, ['Open run', 'Stop']]);
    click(document.body); stubMatchMedia(true);
    const { target: tCP } = open('/runs', apiC); expect((await until(() => q('ul.rows a[href$="/runs/run_c9e4"] .r-meta', tCP), 'phone row')).textContent).toMatch(/^Uploading data/);
    resetSubcase();
    const { target: tPage } = openRoute('/runs/run_c9e4', () => <Run />, { api: 'cloud-upload' }); expect((await until(() => q('.badge', tPage), 'page badge')).textContent?.trim()).toBe('Uploading data');

    const openWaitLine = async (a: MockApi) => {
      const { target: t } = openRoute('/runs/run_q7c5', () => <Run />, { api: a });
      const text = await until(() => qa('p, div', t).map((e) => e.textContent ?? '').find((x) => /Starts (in|after)/.test(x) && /\(.*\)\./.test(x)), 'queue line');
      return { target: t, text: text.replace(/\s+/g, ' ') };
    };
    const { text: noEst } = await openWaitLine(new MockApi('no-throughput', 0));
    expect([/Starts in about/.test(noEst), /Starts in more than|Starts after/.test(noEst), /not known yet/.test(noEst)]).toEqual([false, true, true]);
    const apiW = new MockApi('normal', 0), runsW = apiW.runs.bind(apiW);
    vi.spyOn(apiW, 'runs').mockImplementation(async (...a) => (await runsW(...a)).map((r): RunT => (r.status === 'running' ? { ...r, epoch: 1, step: 3, steps_per_epoch: 50, eta_s: 23 } : r)));
    const { target: tW, text: wText } = await openWaitLine(apiW);
    expect([wText.includes('23s left'), wText.includes('time left not known yet'), /about (under|~)/.test(wText), /more than \d+s/.test(wText), q('#queue', tW)?.textContent?.includes('23s left')]).toEqual([false, true, false, false, false]);

    const apiR = new MockApi('normal', 0); let handlers: RunEventHandlers = {};
    vi.spyOn(apiR, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const { target: tR } = openRoute('/runs/run_q7c5', () => <Run />, { api: apiR });
    const start = await until(() => btn(tR, /Start next/, '.callout button'), 'Start next button'), queued = await apiR.run('run_q7c5'), held = deferred<typeof queued>(), real = apiR.run.bind(apiR);
    let firstReq = true; vi.spyOn(apiR, 'run').mockImplementation((id: string) => (firstReq ? ((firstReq = false), held.promise) : real(id)));
    vi.spyOn(apiR, 'moveRun').mockRejectedValue(new ApiError(409, 'run_not_queued', "run 'run_q7c5' is starting, not waiting in the queue"));
    start.click(); await until(() => !firstReq, 'refresh requested');
    handlers.status?.({ status: 'running', error: null, steps_per_epoch: 50, epochs: queued.epochs }); flushSync(); expect(q('.badge', tR)?.textContent?.trim()).toBe('Running');
    held.resolve({ ...queued, status: 'queued', queue_position: null }); await settle(2); expect(q('.badge', tR)?.textContent?.trim()).toBe('Running');
  });
});
