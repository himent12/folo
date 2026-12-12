// @vitest-environment happy-dom
// Consolidated Run route tests: not-found, delete, metrics failure, removed dataset, unvalidated/never-trained runs,
// Stop/Resume & navigation isolation, responsive/reading-order layout, queued expectations, and pending final results (#327).
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { MockApi } from '$lib/api/mock';
import type { Dataset, Epoch, Run as RunT, RunMetrics, Step } from '$lib/api/types';
import { parse, router } from '$lib/router';
import { pageCommandList } from '$lib/shell/pageCommands';
import { toast } from '$lib/ui/toast';
import Run from './Run';
import {
  btn, click, deferred, findByText, openRoute, q, qa, readSource, settle, stubAnimationFrames, stubMatchMedia, teardownRoute, tickFake, until,
} from './routeTestHarness.testing';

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
  it('handles not-found, delete replacement, metrics failure + Retry, and removed dataset (static + live)', async () => {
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

  it('handles never-trained, interrupted, first-epoch stopped runs, and failed-run Check dataset visibility', async () => {
    const openNever = async (change: Partial<RunT>, steps: Step[] = [], ready = '.metrics .never', prep?: (api: MockApi) => void) =>
      openRun((rs) => rs.find((r) => r.status === 'completed')!, {
        change: { epoch: 0, step: 0, best: null, model_id: null, ...change }, ready,
        prep: (api) => {
          api.runMetrics = async () => ({ steps, epochs: [] });
          api.runLogs = async () => ({ lines: [{ t: '2026-11-11T10:00:00Z', level: 'error', message: 'dataset folder not found' }], total: 1 });
          prep?.(api);
        },
      });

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

  it('stops through LiveRun, gates/deduplicates Resume in palette, and isolates Stop dialog/toast across navigation', async () => {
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
  it('orders completed actions, preserves CSS reading order, adapts phone/tablet layouts, and formats queued Later copy', async () => {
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

    // Phone & tablet layouts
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

    // Queued Config & Later wording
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

  it('keeps streamed epoch, holds loading on missed/lagging history, shows Retry on error, and reports truly unvalidated failure', async () => {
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

    // 3. Reconnect with lagging single & multi-epoch history
  });

  it('holds loading on lagging reconnect history, shows Retry on error, and reports unvalidated failure', async () => {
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
