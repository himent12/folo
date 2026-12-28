// @vitest-environment happy-dom
// Consolidated Overview page & component tests: onboarding, live/watched runs, Best models, activity strip, focus & --token recovery, SSE reconciliation (R1/R2/R4/R15/R17), pure helpers, datasetPresence, MachineFoot, and AlsoRunning.
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type RunEventHandlers } from '$lib/api/client';
import { TOKEN_WALL } from '$lib/api/handshake';
import { hub } from '$lib/api/index';
import { STREAM_GRACE_MS, streamedStatus } from '$lib/api/live';
import { MockApi, type Scenario } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import { runsChanged } from '$lib/api/runs';
import type { BenchEntry, Gpu, Run, SystemInfo } from '$lib/api/types';
import { deviceName } from '$lib/format';
import { parse, router } from '$lib/router';
import type { ScoreContext } from '$lib/scoreSummary';
import RunWatch from '$lib/shell/RunWatch.tsx';
import SidebarLive from '$lib/shell/SidebarLive';
import { activeRuns, effectiveRuns, noteRunEnded, watched } from '$lib/shell/runList';
import Overview from './Overview';
import { AlsoRunning, MachineFoot } from './overview/LiveRunCard';
import { bestNote, datasetPresence, runGpu, slotRun, unrankedKinds, type DatasetPresence } from './overview/newDatasets';
import { openPlaygroundImage, takePlaygroundImage } from './playground/openImage';
import RunPage from './Run';
import { makeCloud } from './run/testHelpers';
import {
  deferred, HEALTH, idleRuns, mountRoot, mountView, onTeardown, openRoute, q, qa, readSource,
  resetSubcase, setupHub, stubDescriptor, teardownRoute, tickFake, unmountViews, until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (api: Scenario | MockApi = 'normal') => openRoute('/', () => <Overview />, { api });
const clearWatched = () => { resetSubcase(); watched.runs = undefined; watched.since = null; watched.source = undefined; };
const training = (t: HTMLElement, ready: (text: string) => boolean, what: string) =>
  until(() => { const s = q('.live', t)?.textContent ?? ''; return ready(s) ? s : null; }, what);
const txt = (sel: string, t: HTMLElement) => q(sel, t)?.textContent ?? '';

describe('Overview page', () => {
  it('hands an image to one Playground visit on the same server, without putting it in history', async () => {
    const { target } = open();
    const picker = await until(() => q<HTMLInputElement>('input[type="file"]', target), 'image picker');
    const action = qa<HTMLButtonElement>('button', target).find((b) => b.textContent?.trim() === 'Open image')!;
    const file = new File(['example'], 'inspection.png', { type: 'image/png' });
    const browse = vi.spyOn(picker, 'click').mockImplementation(() => {});
    action.click();
    expect(browse).toHaveBeenCalledOnce();
    Object.defineProperty(picker, 'files', { value: [file] });
    picker.dispatchEvent(new Event('change', { bubbles: true }));
    expect(router.route.name).toBe('playground');
    expect(location.hash).toBe('#/playground');
    expect(takePlaygroundImage()).toBe(file);
    expect(takePlaygroundImage()).toBeNull();
    router.go('/');
    openPlaygroundImage(file);
    hub.epoch++;
    expect(takePlaygroundImage()).toBeNull();
    router.go('/');
    openPlaygroundImage(file);
    router.route = parse('#/playground');
    expect(takePlaygroundImage()).toBeNull();
  });

  it('handles onboarding/demo/offline, watched running/starting/only-run states, dataset names, run-list errors, R4 switch, and #309 dedup', async () => {
    const { target } = open('empty'), toggle = await until(() => q<HTMLInputElement>('figure input[role=switch]', target), 'example');
    expect([toggle.disabled, Boolean(q('figure .placeholder', target)), q('figure .box', target)]).toEqual([true, true, null]);
    q('figure img', target)!.dispatchEvent(new Event('load')); flush();
    expect([q('figure .placeholder', target), toggle.disabled, toggle.checked, qa<HTMLAnchorElement>('.ob-actions a', target).map((a) => a.hash)]).toEqual([null, false, true, ['#/datasets?add=folder', '#/datasets?add=synthetic']]);
    toggle.click(); flush(); expect(toggle.checked).toBe(false);
    q('figure img', target)!.dispatchEvent(new Event('error')); flush(); expect([q('figure', target), Boolean(q('.ob-actions a', target))]).toEqual([null, true]);

    const { target: offline } = open('error'), demo = await until(() => q<HTMLAnchorElement>('.demo a', offline), 'offline help'), link = new URL(demo.href);
    expect([link.origin, link.searchParams.get('mock'), link.searchParams.has('scenario'), txt('.err .cmd code', offline), q('header a[href="#/runs/new"]', offline), Boolean(q('.err a[href="#/settings?section=connection"]', offline))]).toEqual([location.origin, '1', false, 'folo serve', null, true]);

    const runs = await idleRuns(), run = runs.find((r) => r.status === 'completed')!, all = await new MockApi('normal', 0).datasets(), made = all.find((d) => d.id === run.config.dataset_id)!;
    watched.runs = runs.map((r) => (r.id === run.id ? { ...r, status: 'running' } : r));
    expect(await training(open('loading').target, (s) => s.includes(run.name), 'the run')).not.toContain('Nothing is training');
    watched.runs = runs.map((r) => (r.id === run.id ? { ...r, status: 'queued', queue_position: null, epoch: 0, step: 0, best: null } : r));
    const st = await training(open('loading').target, (s) => s.includes(run.name), 'the starting run'); expect([st.includes('Starting'), st.includes('Queued')]).toEqual([true, false]);
    watched.runs = [{ ...run, status: 'running' }]; const { target: t3 } = open('loading');
    await training(t3, (s) => s.includes(run.name), 'the only run'); expect([txt('#recent-runs', t3).includes('No runs yet'), txt('#recent-runs', t3).includes('No other runs')]).toEqual([false, true]);
    watched.runs = undefined; const { target: t4 } = open('loading'); expect([Boolean(q('.live .idle-sk', t4)), txt('.live', t4).includes('Epoch')]).toEqual([true, false]);

    watched.runs = runs; const api = new MockApi('normal', 0); let answer: (v: typeof all) => void = () => {}; api.datasets = () => new Promise((res) => (answer = res));
    const { target: tDs } = open(api), recent = () => q('#recent-runs tbody', tDs)!;
    await until(() => qa('tr.link', recent()).length > 0, 'recent rows'); expect([/ds_/.test(recent().textContent ?? ''), Boolean(q('.ds .sk', recent()))]).toEqual([false, true]);
    const first = answer; first(all.filter((d) => d.id !== run.config.dataset_id)); await until(() => answer !== first, 'second datasets read'); expect(recent().textContent).not.toContain('(removed)');
    answer(all.filter((d) => d.id !== run.config.dataset_id)); await until(() => recent().textContent?.includes(`${run.dataset!.name} (removed)`), 'removed label'); expect(recent().textContent).not.toMatch(/ds_/);

    let reads = 0; const api2 = new MockApi('normal', 0); api2.datasets = async () => (++reads === 1 ? all.filter((d) => d.id !== made.id) : all); watched.runs = runs;
    const { target: tNew } = open(api2); await until(() => reads === 2 && txt('#datasets', tNew).includes(made.name), 'new dataset');
    expect([txt('#recent-runs tbody', tNew).includes(made.name), txt('#recent-runs tbody', tNew).includes('(removed)')]).toEqual([true, false]);
    watched.runs = [...runs]; flush(); expect(reads).toBe(2);

    clearWatched(); const failApi = new MockApi('normal', 0); failApi.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    const { target: tFail } = open(failApi); await until(() => tFail.textContent?.includes('Could not load recent runs') && q('#best-models .unranked', tFail), 'failure state');
    expect([tFail.textContent?.includes('Could not check what is training'), tFail.textContent?.includes('Could not load this'), txt('#best-models .unranked', tFail)]).toEqual([true, false, expect.stringMatching(/not ranked: could not load runs\.$/)]);

    const runA = { ...run, name: 'only-on-server-a', status: 'running' as const }, a = new MockApi('normal', 0); a.runs = async () => runs.map((r) => (r.id === runA.id ? runA : r));
    watched.runs = undefined; watched.since = null; watched.source = undefined;
    const { target: shell } = openRoute('/', () => (<><RunWatch /><SidebarLive collapsed={false} /></>), { api: a });
    await until(() => shell.textContent?.includes(runA.name), 'server A run');
    const b = new MockApi('normal', 0); b.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    hub.api = b; hub.epoch++; flush(); expect([watched.runs, shell.textContent?.includes(runA.name)]).toEqual([undefined, false]);
    const { target: tB } = openRoute('/', () => <Overview />, { api: b, replace: false });
    await until(() => tB.textContent?.includes('Could not load recent runs') && tB.textContent?.includes('Could not check what is training'), 'server B error');
    expect([tB.textContent?.includes(runA.name), shell.textContent?.includes(runA.name)]).toEqual([false, false]);

    resetSubcase(); vi.useFakeTimers();
    const cApi = new MockApi('normal', 0), held = deferred(), list = cApi.runs.bind(cApi), runsSpy = vi.spyOn(cApi, 'runs').mockImplementation(async () => (await held.promise, list())), sysSpy = vi.spyOn(cApi, 'system');
    watched.runs = undefined; watched.since = null; watched.source = undefined; openRoute('/', () => <RunWatch />, { api: cApi }); await tickFake(); expect(runsSpy).toHaveBeenCalledTimes(1);
    const { target: tCold } = mountView(() => <Overview />); await tickFake(); expect(sysSpy).toHaveBeenCalledTimes(1); held.resolve();
    const foot = () => q('footer[aria-label="Machine"]', tCold); for (let i = 0; i < 100 && !foot(); i++) await tickFake();
    expect([Boolean(foot()), runsSpy.mock.calls.length, sysSpy.mock.calls.length]).toEqual([true, 1, 1]);
  });

  it('handles empty/singular datasets and onboarding', async () => {
    watched.runs = await idleRuns();
    const emptyDs = new MockApi('normal', 0); emptyDs.datasets = async () => []; const { target: t0 } = open(emptyDs);
    const links = await until(() => { const f = qa<HTMLAnchorElement>('.live a, #datasets a', t0).filter((a) => a.textContent?.includes('Add dataset')); return f.length >= 2 ? f : null; }, 'empty dataset links');
    expect([links.every((a) => a.getAttribute('href') === '#/datasets?add=folder'), txt('.live', t0).includes('New run')]).toEqual([true, false]);

    const oneApi = new MockApi('normal', 0), one = { ...(await oneApi.datasets())[0]!, classes: ['part'], splits: { train: 1, val: 0, test: 0 } };
    oneApi.datasets = async () => [one]; oneApi.dataset = async () => one; const { target: t1 } = open(oneApi), card1 = await until(() => q('#datasets li.card[data-id]', t1), 'singular card');
    expect([card1.textContent?.includes('1 image'), card1.textContent?.includes('1 class'), /1 (images|classes)/.test(card1.textContent ?? '')]).toEqual([true, true, false]);

    const obApi = new MockApi('empty', 0), sysHold = deferred<SystemInfo>(), realSys = obApi.system.bind(obApi); obApi.system = () => sysHold.promise; watched.runs = undefined;
    const { target: tOb } = open(obApi), line = await until(() => q<HTMLElement>('.onboard .ob-alt', tOb), 'first-run card');
    expect([line.classList.contains('held'), line.getAttribute('aria-hidden'), q('a', line)]).toEqual([true, 'true', null]);
    sysHold.resolve(await realSys()); const labelLink = await until(() => q<HTMLAnchorElement>('.onboard .ob-alt:not(.held) a', tOb), 'labeling link');
    expect([labelLink.textContent, labelLink.getAttribute('href')]).toEqual(['Label them with an agent', '#/datasets/label']);

    clearWatched(); const pubApi = new MockApi('empty', 0), [m] = await new MockApi('normal', 0).models();
    pubApi.models = async () => [{ ...m!, id: 'folo-n', name: 'folo-n', run_id: null, source: 'published' }];
    const { target: tPub } = open(pubApi);
    await until(() => q('.onboard', tPub), 'onboarding with published weights');
  });

  it('shows activity strip for labeling, benchmarks, loops, and terminating cloud instances', async () => {
    watched.runs = await idleRuns(); const actApi = new MockApi('normal', 0), [[job], [bench]] = await Promise.all([actApi.labelJobs(), actApi.benches()]), [entry] = await actApi.benchEntries(bench!.id);
    actApi.labelJobs = async () => [{ ...job!, status: 'running', run: { ...job!.run!, finished: null, total: 40, done: 12 } }];
    actApi.benches = async () => [{ ...bench!, active: true }]; actApi.benchEntries = async () => [{ ...entry!, name: 'folo-n-best', status: 'running', progress: { done: 1479, total: 3219, condition: null, severity: null } }];
    const { target: tAct } = open(actApi), strip = await until(() => (txt('.activity', tAct).includes('folo-n-best · 45%') ? q('.activity', tAct) : null), 'activity strip');
    expect([strip.textContent?.includes(bench!.name), strip.textContent?.includes(job!.name), strip.textContent?.includes('12 of 40 images'), q('a', strip)!.getAttribute('href')]).toEqual([true, true, true, `#/datasets/label/${job!.id}`]);

    const answers: Promise<unknown>[] = []; actApi.labelJobs = () => (answers[0] = Promise.resolve([{ ...job!, status: 'idle' as const }])); actApi.benches = () => (answers[1] = Promise.resolve([{ ...bench!, active: false }]));
    const { target: tIdle } = open(actApi); await until(() => answers.filter(Boolean).length === 2, 'idle lists'); await Promise.all(answers); flush(); expect(q('.activity', tIdle)).toBeNull();

    const loopApi = new MockApi('normal', 0), benches = await loopApi.benches(), loops = await Promise.all(benches.map((x) => loopApi.benchLoops(x.id))), bWithLoop = benches[loops.findIndex((l) => l.length > 0)]!, loop = loops.find((l) => l.length > 0)![0]!;
    loopApi.labelJobs = async () => []; loopApi.benches = async () => [{ ...bWithLoop, active: true }]; loopApi.benchEntries = async () => [];
    loopApi.benchLoops = async () => [{ ...loop, status: 'running', phase: 'labeling', finished: null, verdict: null, generations: [loop.generations[0]!, { ...loop.generations[0]!, generation: 1, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null }] }];
    const { target: tLoop } = open(loopApi), lStrip = await until(() => (txt('.activity', tLoop).includes(loop.name) ? q('.activity', tLoop) : null), 'loop strip');
    expect([lStrip.textContent?.includes('Labeling for gen 1'), lStrip.textContent?.includes('An entry or a loop is running'), qa('a', lStrip).map((a) => a.getAttribute('href'))]).toEqual([true, false, [`#/benchmarks/${bWithLoop.id}/loops/${loop.id}`]]);

    const cApi = new MockApi('normal', 0); cApi.labelJobs = async () => []; cApi.benches = async () => [];
    const [inst] = await new MockApi('cloud-trouble', 0).cloudInstances(), stuck = { ...inst!, status: 'terminating' as const, error: 'the provider did not answer (502)' };
    cApi.cloudInstances = async () => [stuck, { ...stuck, id: 'ci_gone', name: 'gone', status: 'terminated' as const, error: null }];
    const { target: tC } = open(cApi), cStrip = await until(() => (txt('.activity', tC).includes(stuck.name) ? q('.activity', tC) : null), 'cloud strip');
    expect([cStrip.textContent?.includes('Termination not confirmed: it may still be billed'), cStrip.textContent?.includes('gone'), q('a', cStrip)!.getAttribute('href')]).toEqual([true, false, '#/settings?section=cloud']);
  });

  it('refreshes Best models on run lifecycle and formats summary table/footnote', async () => {
    const runs = await idleRuns(), run = runs.find((r) => r.status === 'completed')!, mApi = new MockApi('normal', 0), models = vi.spyOn(mApi, 'models');
    const list = runs.map((r) => (r.id === run.id ? { ...r, status: 'running' as const } : r)); watched.runs = list; const { target: tM } = open(mApi);
    await training(tM, (t) => t.includes(run.name), 'the run'); await until(() => models.mock.calls.length === 1, 'initial models');
    watched.runs = [...list]; flush(); expect(models).toHaveBeenCalledTimes(1);
    watched.runs = list.map((r) => (r.id === run.id ? { ...r, status: 'completed' } : r)); flush(); expect(models).toHaveBeenCalledTimes(2);
    await training(tM, (t) => t.includes('Nothing is training'), 'empty slot'); watched.runs = list.filter((r) => r.id !== run.id); flush(); expect(models).toHaveBeenCalledTimes(3);

    watched.runs = await idleRuns(); const apiN = new MockApi('normal', 0), [ds, ms] = await Promise.all([apiN.datasets(), apiN.models()]), { target: tN } = open(apiN);
    const table = await until(() => { const t = q('#best-models table[aria-label="Best models"]', tN); return t?.querySelector('tbody tr') && q('#datasets li.card[data-id]', tN) ? t : null; }, 'lists'), row = q('tbody tr', table)!;
    expect([txt('.facts', tN), qa<HTMLAnchorElement>('header a', tN).find((a) => a.textContent?.trim() === 'New run')?.getAttribute('href'), qa('thead th', table).map((th) => th.textContent), qa('td', row).length, qa('#datasets li.card[data-id]', tN).length, Boolean(q('td.ds .ds-name', row))]).toEqual([
      `${ds.length} datasets · ${ms.length} models · nothing training`, '#/runs/new', ['Dataset', 'Best model', 'mAP50-95'], 3, Math.min(4, ds.length), true,
    ]);
    expect(q('td a.name', row)?.getAttribute('href')).toMatch(/^#\/models\//);
    expect(readSource('src/routes/Overview.tsx')).toMatch(/@media \(min-width: 1280px\) \{[^@]*grid-template-columns: minmax\(0, 2fr\) minmax\(380px, 1fr\);/);
    const narrow = readSource('src/routes/overview/BestModels.tsx').match(/@container \(max-width: 479\.98px\) \{([\s\S]*?)\n {2}\}/)![1]!;
    expect([narrow.includes('.ds-line'), /white-space: normal|overflow-wrap/.test(narrow)]).toEqual([true, false]);

    const api9 = new MockApi('normal', 0), [[d0], [m0]] = await Promise.all([api9.datasets(), api9.models()]);
    const datasets = Array.from({ length: 9 }, (_, i) => ({ ...d0!, id: `ds_t${i}`, name: `set ${i}` })), runs9 = datasets.map((d, i) => ({ ...runs[0]!, id: `run_t${i}`, name: `run ${i}`, status: 'completed' as const, config: { ...runs[0]!.config, dataset_id: d.id }, dataset: { name: d.name, classes: d.classes } }));
    api9.datasets = async () => datasets; api9.dataset = async (id: string) => datasets.find((d) => d.id === id)!;
    api9.models = async () => [...runs9.map((r, i) => ({ ...m0!, id: `m_t${i}`, name: `${r.name}-best`, run_id: r.id, source: 'run' as const })), { ...m0!, id: 'folo-n', name: 'folo-n', run_id: null, source: 'published' as const }];
    watched.runs = runs9; const { target: t9 } = open(api9);
    expect(await until(() => q('#best-models .unranked', t9)?.textContent, 'Best models footnote')).toBe('3 more datasets in All models. 1 model trained elsewhere (imported or downloaded) is not ranked.');
  });

  it('renders local, cloud, and CPU live cards', async () => {
    watched.runs = undefined; const locApi = new MockApi('normal', 0), [locRuns, sys] = await Promise.all([locApi.runs(), locApi.system()]), running = locRuns.find((r) => r.status === 'running')!;
    const { target: tLoc } = open(locApi), card = await until(() => (q('.live .card .foot', tLoc) && q('.live .card .legend', tLoc) ? q('.live .card', tLoc) : null), 'local live panel');
    expect([q('header h2', card)?.textContent, Boolean(q('header .rail[role=progressbar]', card)), qa('.kpis .tile .label', card).map((l) => l.textContent), q('header .meta', card)?.textContent?.includes(deviceName(running.device)), q('.foot', card)?.textContent?.includes(`CPU · ${sys.cpu.threads} threads`), q('.foot', card)?.textContent?.includes('Memory'), qa('.legend li .name', card).map((n) => n.textContent)]).toEqual([running.name, true, ['Epoch', 'mAP50-95 · latest', 'Throughput', 'Time left'], true, true, true, ['mAP50-95', 'mAP50', 'best']]);
    expect(q('.kpis .tile .sub', card)?.textContent).toMatch(/^\d+% complete$/);
    const ranges = qa<HTMLButtonElement>('[aria-label="Chart range"] [role=radio]', card);
    expect(ranges.map((b) => [b.textContent, b.getAttribute('aria-checked')])).toEqual([['So far', 'true'], [`All ${running.epochs}`, 'false']]);
    ranges[1]!.click(); flush(); expect(ranges.map((b) => b.getAttribute('aria-checked'))).toEqual(['false', 'true']);

    const clApi = new MockApi('cloud-training', 0), clRuns = await clApi.runs(), cloud = clRuns.find((r) => r.id === 'run_c7b1')!;
    watched.runs = clRuns.map((r) => (r.id === cloud.id ? r : ['running', 'queued'].includes(r.status) ? { ...r, status: 'completed', queue_position: null } : r));
    const { target: tCl } = open(clApi), clCard = await until(() => (q('.live .card header h2', tCl)?.textContent === cloud.name && q('.live .card .legend', tCl) ? q('.live .card', tCl) : null), 'cloud run');
    expect(q('header .meta', clCard)?.textContent).toContain('RTX 4090'); await new Promise((ok) => setTimeout(ok, 50)); flush(); expect(q('.foot', clCard)).toBeNull();

    const cpuApi = new MockApi('normal', 0), nRuns = await cpuApi.runs(), rLive = nRuns.find((r) => r.status === 'running')!, cpu: Run = { ...rLive, device: 'AMD Ryzen 9 7950X (cpu)', config: { ...rLive.config, device: 'cpu' } }, getRun = cpuApi.run.bind(cpuApi);
    cpuApi.run = (id, ...rest) => (id === cpu.id ? Promise.resolve(cpu) : getRun(id, ...rest)); cpuApi.system = () => Promise.reject(new Error('down')); watched.runs = nRuns.map((r) => (r.id === cpu.id ? cpu : r));
    const { target: tCpu } = open(cpuApi), cpuCard = await until(() => (q('.live .card .legend', tCpu) ? q('.live .card', tCpu) : null), 'CPU live panel');
    expect([q('header .meta', cpuCard)?.textContent?.includes('Ryzen 9 7950X'), q('.foot', cpuCard)]).toEqual([true, null]);
  });

  it('preserves focus across live run transitions and handles --token refusal recovery', async () => {
    const runs = await idleRuns(), [first, second] = runs; watched.runs = runs.map((r) => (r.id === first!.id ? { ...r, status: 'running' as const } : r));
    const { target: tFoc } = open('normal'); await training(tFoc, (t) => t.includes(first!.name), 'first live run');
    const cta = () => q<HTMLAnchorElement>('.live .cta a', tFoc)!; cta().focus(); cta().dispatchEvent(new FocusEvent('focusin', { bubbles: true })); expect(document.activeElement).toBe(cta());
    cta().dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null })); watched.runs = runs.map((r) => (r.id === second!.id ? { ...r, status: 'running' as const } : r)); flush();
    await training(tFoc, (t) => t.includes(second!.name), 'second live run'); await until(() => document.activeElement === cta() && cta().getAttribute('href') === `#/runs/${second!.id}`, 'focus on second CTA');
    watched.runs = runs; flush(); await training(tFoc, (t) => t.includes('Nothing is training'), 'idle training panel'); await until(() => document.activeElement === q('h1[data-route-focus]', tFoc), 'focus on route heading');

    resetSubcase(); vi.useFakeTimers(); let needsToken = true;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/health')) return Response.json(HEALTH);
      if (needsToken) return Response.json({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, { status: 401 });
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url.endsWith('/api/runs')) return Response.json({ runs: [] }); if (url.endsWith('/api/models')) return Response.json({ models: [] }); if (url.endsWith('/api/datasets')) return Response.json({ datasets: [] });
      if (url.endsWith('/api/system')) return Response.json({ version: '0.1.0', cpu: { name: 'CPU', cores: 4 }, gpus: [], memory_bytes: 0, features: [] }); return Response.json({});
    });
    watched.runs = undefined; watched.since = null; watched.source = undefined; router.route = parse('#/');
    const connecting = hub.connect(), { target: tTok } = mountView(() => <Overview />); onTeardown(() => { hub.mode = 'mock'; }); await connecting; flush();
    expect([hub.mode, hub.refused, Boolean(q('.live .err', tTok)), q('#recent-runs', tTok), q('#best-models', tTok), txt('.live .err .msg', tTok).includes('folo serve --token'), txt('.page .facts', tTok), qa('.live .err .acts button, .live .err .acts a', tTok).map((el) => el.textContent?.trim()), q('.live .err .acts a.primary', tTok)?.getAttribute('href'), txt('.live .err .hint', tTok).includes('allows access from Studio'), q('.live .err .cmd', tTok)]).toEqual([
      'connecting', TOKEN_WALL, true, null, null, true, 'Not connected', ['Connection settings', 'Retry'], '#/settings?section=connection', true, null,
    ]);
    needsToken = false; const retryBtn = q<HTMLButtonElement>('.live .err .acts button', tTok)!; retryBtn.focus(); retryBtn.dispatchEvent(new FocusEvent('focusin', { bubbles: true })); retryBtn.click();
    await tickFake(); await until(() => hub.mode === 'live' && q('.live .err', tTok) === null, 'recovered live mode'); expect(document.activeElement).not.toBe(document.body);
  });
});

describe('Overview & shell live reconciliation (R15 + R1/R2)', () => {
  const isIdle = (t: HTMLElement) => [txt('.facts', t).includes('nothing training'), txt('.live', t).includes('Nothing is training')];
  async function setupLiveCase(opts: { runsImpl?: (call: number, list: Run[], signal?: AbortSignal) => Promise<Run[]>; withShell?: boolean; path?: string; page?: () => JSX.Element; seedWatched?: boolean; prep?: (ctx: { api: MockApi; liveRun: Run; runs: Run[]; initialList: Run[] }) => void } = {}) {
    const api = new MockApi('normal', 0), liveRun = (await api.runs()).find((r) => r.status === 'running')!, runs = await idleRuns(), initialList = runs.map((r) => (r.id === liveRun.id ? liveRun : r)), byId = new Map<string, RunEventHandlers>();
    let [eventOpens, runsCalls] = [0, 0];
    api.runEvents = (id, h) => (eventOpens++, byId.set(id, h), () => {}); api.run = async () => liveRun;
    if (opts.runsImpl) api.runs = (sig?: AbortSignal) => opts.runsImpl!(++runsCalls, initialList, sig);
    if (opts.seedWatched) watched.runs = initialList;
    opts.prep?.({ api, liveRun, runs, initialList });
    const renderPage = opts.page ?? (() => <Overview />), code = opts.withShell === false ? renderPage : () => (<><SidebarLive collapsed={false} />{renderPage()}<RunWatch /></>);
    const { target } = openRoute(opts.path ?? '/', code, { api });
    return {
      api, target, liveRun, runs, initialList, byId, handlers: () => byId.get(liveRun.id) ?? {},
      emitStatus: (status: 'completed' | 'stopped') => { byId.get(liveRun.id)?.status?.({ status, error: null }); flush(); },
      waitLive: () => until(() => txt('.facts', target).includes('1 run training') && streamedStatus(liveRun.id) === 'running', 'live'),
      get eventOpens() { return eventOpens; }, get runsCalls() { return runsCalls; },
    };
  }

  it('withholds ETA on stream loss/cloud offline and reconciles SSE completion, queue advance, and failed refresh', async () => {
    vi.useFakeTimers();
    try {
      stubDescriptor(HTMLElement.prototype, 'clientWidth', { get: () => 800 });
      const ctx = await setupLiveCase({ runsImpl: async (_, list) => list }); await tickFake(20);
      const labels = () => txt('.live .chart-body .plot svg', ctx.target);
      q<HTMLElement>('[aria-label="Chart range"] button:last-child', ctx.target)!.click(); await tickFake(20); expect(labels()).toContain('ETA ');
      ctx.handlers().connection?.('reconnecting'); await tickFake(STREAM_GRACE_MS + 1); expect([labels().includes('last known'), labels().includes('ETA ')]).toEqual([true, false]);
      ctx.handlers().connection?.('open'); flush(); expect(labels()).toContain('last known');
      ctx.handlers().status?.({ status: 'running', error: null }); await tickFake(20); expect(labels()).toContain('ETA ');
    } finally { vi.useRealTimers(); }

    resetSubcase(); const ctx2 = await setupLiveCase({ runsImpl: async (_, list) => list }); await ctx2.waitLive();
    const cloud = makeCloud({ phase: 'training', unanswered_since: new Date().toISOString() }); ctx2.handlers().cloud?.(cloud);
    const card = () => txt('.live .card', ctx2.target), sidebar = () => q('a.live-run', ctx2.target)?.getAttribute('aria-label');
    await until(() => card().includes('Awaiting worker'), 'worker offline');
    expect([card().includes('Last throughput'), card().includes('Worker not answering'), sidebar()?.includes('Worker not answering'), sidebar()?.includes(' left'), activeRuns()]).toEqual([true, true, true, false, expect.objectContaining({ training: 1, live: false, held: true })]);
    ctx2.handlers().cloud?.({ ...cloud, unanswered_since: null }); await until(() => !card().includes('Awaiting worker'), 'worker online');
    expect([card().includes('Last throughput'), sidebar()?.includes('Worker not answering'), activeRuns()]).toEqual([false, false, expect.objectContaining({ training: 1, live: true, held: false })]);

    clearWatched(); let resolveNext: ((v: Run[]) => void) | null = null;
    const c3 = await setupLiveCase({ runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : new Promise<Run[]>((res) => (resolveNext = res))) });
    await until(() => txt('.facts', c3.target).includes('1 run training') && txt('.live .card h2', c3.target) === c3.liveRun.name && q('a.live-run', c3.target) && activeRuns().training === 1 && streamedStatus(c3.liveRun.id) === 'running', 'live state');
    expect(c3.eventOpens).toBe(1); const seqBefore = watched.source!.committedSeq;
    const liveRegion = q('[aria-live="polite"]', c3.target)!, announcements: string[] = [];
    const obs = new MutationObserver(() => { const s = liveRegion.textContent?.trim(); if (s) announcements.push(s); }); obs.observe(liveRegion, { childList: true, characterData: true, subtree: true }); onTeardown(() => obs.disconnect());
    c3.emitStatus('completed');
    expect([...isIdle(c3.target), txt('#recent-runs tbody', c3.target).includes(c3.liveRun.name), txt('#recent-runs tbody', c3.target).includes('Completed'), q('a.live-run', c3.target), c3.eventOpens, c3.runsCalls, Boolean(resolveNext), activeRuns()]).toEqual([true, true, true, true, null, 1, 2, true, expect.objectContaining({ training: 0, live: false })]);
    resolveNext!(c3.initialList.map((r) => (r.id === c3.liveRun.id ? { ...r, status: 'completed' } : r))); await until(() => watched.source!.committedSeq > seqBefore, 'committed list'); flush();
    expect([txt('.facts', c3.target).includes('nothing training'), txt('#recent-runs tbody', c3.target).includes('Completed'), q('a.live-run', c3.target), c3.eventOpens, announcements.some((a) => a.includes('started training'))]).toEqual([true, true, null, 1, false]);

    let nextRun!: Run;
    const qCtx = await setupLiveCase({ withShell: false, prep: ({ api, liveRun, runs }) => { nextRun = { ...runs.find((r) => r.id !== liveRun.id)!, status: 'queued' as const, queue_position: 1, epoch: 0, step: 0, best: null, cloud: undefined }; const list = runs.map((r) => (r.id === liveRun.id ? liveRun : r.id === nextRun.id ? nextRun : r)); api.run = async (id) => list.find((r) => r.id === id)!; api.runs = () => new Promise<Run[]>(() => {}); watched.runs = list; } });
    await qCtx.waitLive(); qCtx.emitStatus('stopped');
    expect([txt('.facts', qCtx.target).includes('nothing training'), txt('.live .card h2', qCtx.target), txt('.live .card', qCtx.target).includes('Starting'), txt('#recent-runs tbody', qCtx.target).includes(qCtx.liveRun.name), txt('#recent-runs tbody', qCtx.target).includes('Stopped'), activeRuns()]).toEqual([true, nextRun.name, true, true, true, expect.objectContaining({ training: 0, queued: 1, live: false })]);

    const fCtx = await setupLiveCase({ runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : Promise.reject(new ApiError(0, 'offline', 'down'))) });
    await fCtx.waitLive(); fCtx.emitStatus('completed'); await until(() => fCtx.runsCalls >= 2, 'refresh attempt'); await Promise.resolve(); flush(); expect(isIdle(fCtx.target)).toEqual([true, true]);
    hub.epoch++; flush(); watched.runs = fCtx.initialList; flush(); expect(activeRuns().training).toBe(1);
  });

  it('reconciles resumed runs, aborts, Run detail SSE, and fallback poll', async () => {
    const rCtx = await setupLiveCase({ runsImpl: (call, list) => (call === 2 ? Promise.reject(new ApiError(0, 'offline', 'down')) : Promise.resolve(list)) });
    await rCtx.waitLive(); rCtx.emitStatus('stopped'); await until(() => rCtx.runsCalls === 2, 'failed refresh'); await Promise.resolve(); flush();
    expect([txt('.facts', rCtx.target).includes('nothing training'), q('a.live-run', rCtx.target)]).toEqual([true, null]);
    await watched.source!.refresh(); flush(); await until(() => txt('.facts', rCtx.target).includes('1 run training') && txt('.live .card h2', rCtx.target) === rCtx.liveRun.name && q('a.live-run', rCtx.target) && streamedStatus(rCtx.liveRun.id) === 'running', 'resumed live run');
    rCtx.api.runs = () => Promise.reject(new ApiError(0, 'offline', 'down')); noteRunEnded({ ...rCtx.liveRun, status: 'stopped' }); flush();
    expect(effectiveRuns(rCtx.initialList)?.find((r) => r.id === rCtx.liveRun.id)?.status).toBe('running');

    clearWatched(); let resolveThird: ((v: Run[]) => void) | null = null;
    const aCtx = await setupLiveCase({ runsImpl: (call, list, sig) => call === 1 ? Promise.resolve(list) : call === 2 ? new Promise<Run[]>((_, rej) => sig?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')), { once: true })) : new Promise<Run[]>((res) => (resolveThird = res)) });
    await aCtx.waitLive(); expect(aCtx.eventOpens).toBe(1); aCtx.emitStatus('completed'); expect(aCtx.runsCalls).toBe(2); await Promise.resolve(); runsChanged();
    const thirdSeq = watched.source!.requestSeq; expect(aCtx.runsCalls).toBe(3); await Promise.resolve(); await Promise.resolve(); flush();
    expect([...isIdle(aCtx.target), q('a.live-run', aCtx.target), aCtx.eventOpens]).toEqual([true, true, null, 1]);
    resolveThird!(aCtx.initialList.map((r) => (r.id === aCtx.liveRun.id ? { ...r, status: 'completed' } : r))); await until(() => watched.source!.committedSeq >= thirdSeq, 'third commit'); flush();
    expect([txt('.facts', aCtx.target).includes('nothing training'), aCtx.eventOpens]).toEqual([true, 1]);

    const iCtx = await setupLiveCase({ withShell: false, seedWatched: true, prep: ({ api }) => { api.runMetrics = () => new Promise(() => {}); api.runs = () => new Promise<Run[]>(() => {}); } });
    await until(() => txt('.facts', iCtx.target).includes('1 run training') && txt('.live .card h2', iCtx.target) === iCtx.liveRun.name, 'initial live');
    iCtx.emitStatus('completed'); expect([...isIdle(iCtx.target), txt('#recent-runs tbody', iCtx.target).includes('Completed')]).toEqual([true, true, true]);
    unmountViews(); watched.runs = undefined; const pCtx = await setupLiveCase({ withShell: false, seedWatched: true }); await pCtx.waitLive();
    watched.runs = pCtx.initialList.map((r) => (r.id === pCtx.liveRun.id ? { ...r, status: 'completed' } : r)); flush(); expect(isIdle(pCtx.target)).toEqual([true, true]);

    clearWatched(); let doneRun!: Run; const liveRunId = (await new MockApi('normal', 0).runs()).find((r) => r.status === 'running')!.id;
    const dCtx = await setupLiveCase({ path: `/runs/${liveRunId}`, page: () => <RunPage />, runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : new Promise<Run[]>(() => {})), prep: ({ api, liveRun, runs }) => { doneRun = runs.find((r) => r.id !== liveRun.id)!; api.run = (id) => (id === liveRun.id ? new Promise<Run>(() => {}) : Promise.resolve(doneRun)); api.runMetrics = (id) => (id === liveRun.id ? new Promise(() => {}) : Promise.resolve({ steps: [], epochs: [] })); } });
    await until(() => activeRuns().training === 1 && q('a.live-run', dCtx.target) && dCtx.byId.has(dCtx.liveRun.id), 'live run page'); expect(dCtx.runsCalls).toBe(1);
    dCtx.emitStatus('completed'); expect([activeRuns(), q('a.live-run', dCtx.target), dCtx.runsCalls]).toEqual([expect.objectContaining({ training: 0, live: false }), null, 2]);
    router.route = parse(`#/runs/${doneRun.id}`); flush(); await until(() => streamedStatus(doneRun.id) === 'completed', 'historical run'); expect(dCtx.runsCalls).toBe(2);

    resetSubcase(); vi.useFakeTimers();
    try {
      let failShell = false;
      const fb = await setupLiveCase({ runsImpl: (call, list) => (call === 1 ? Promise.resolve(list) : call === 2 ? Promise.reject(new ApiError(0, 'offline', 'down')) : failShell ? new Promise<Run[]>(() => {}) : Promise.resolve(list)) });
      await tickFake(10); expect([txt('.facts', fb.target).includes('1 run training'), streamedStatus(fb.liveRun.id)]).toEqual([true, 'running']);
      fb.emitStatus('stopped'); await tickFake(10); expect([fb.runsCalls, watched.since !== null, ...isIdle(fb.target)]).toEqual([2, true, true, true]);
      failShell = true; await tickFake(2000); expect(txt('.facts', fb.target)).toContain('nothing training');
      failShell = false; await tickFake(3000); await tickFake(10); expect([watched.since !== null, txt('.facts', fb.target).includes('1 run training'), txt('.live .card h2', fb.target)]).toEqual([true, true, fb.liveRun.name]);
    } finally { vi.useRealTimers(); }
  });
});

describe('Overview helpers, datasetPresence, MachineFoot, and AlsoRunning', () => {
  it('selects training slot, formats bestNote, matches GPUs, and tracks datasetPresence transitions', async () => {
    const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) => ({ id, status, ...extra }) as unknown as Run;
    const devRun = (device: string, label: string) => ({ device: label, config: { device } }) as unknown as Pick<Run, 'device' | 'config'>;
    const ctx = (kind: ScoreContext['kind']): ScoreContext => ({ kind, datasetId: null, datasetName: null, split: null });
    const gpus: Gpu[] = [{ ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16e9, util: 0.93 }, { ordinal: 1, name: 'NVIDIA GeForce RTX 3060', backend: 'vulkan', memory_bytes: 12e9, util: 0.12 }];
    for (const [list, want] of [
      [[run('a', 'completed'), run('b', 'running'), run('c', 'queued', { queue_position: 1 })], 'b'], [[run('a', 'stopping'), run('c', 'queued', { queue_position: null })], 'a'],
      [[run('a', 'queued', { queue_position: 1 }), run('b', 'queued', { queue_position: null })], 'b'], [[run('a', 'queued', { queue_position: 2 }), run('b', 'queued', { queue_position: 1 })], 'b'],
      [[run('a', 'completed'), run('b', 'queued')], 'b'], [undefined, undefined], [[run('a', 'completed'), run('b', 'queued', { queue_position: 2 })], undefined], [[run('a', 'queued', { queue_position: null, cloud: {} as Run['cloud'] })], undefined],
    ] as const) expect(slotRun(list)?.id).toBe(want);

    const why = 'evaluation split unknown';
    expect([
      bestNote({ more: 0, elsewhere: 0, unknown: 0, why }), bestNote({ more: 0, ...unrankedKinds([ctx('imported'), ctx('published')]), why }),
      bestNote({ more: 14, ...unrankedKinds([ctx('published'), ctx('run')]), why }), bestNote({ more: 1, elsewhere: 0, unknown: 2, why: 'could not load runs' }),
      runGpu(devRun('cpu', 'AMD Ryzen 9 7950X (cpu)'), gpus), runGpu(devRun('gpu:1', 'NVIDIA GeForce RTX 3060 (vulkan)'), gpus)?.ordinal,
      runGpu(devRun('auto', 'NVIDIA GeForce RTX 4080 SUPER (vulkan)'), gpus)?.ordinal, runGpu(devRun('auto', 'Some other adapter'), gpus), runGpu(devRun('gpu:7', 'x'), gpus),
    ]).toEqual([
      '', '2 models trained elsewhere (imported or downloaded) are not ranked.',
      '14 more datasets in All models. 1 model trained elsewhere (imported or downloaded) is not ranked. 1 model not ranked: evaluation split unknown.',
      '1 more dataset in All models. 2 models not ranked: could not load runs.', null, 1, 0, null, null,
    ]);

    type List = { id: string }[];
    const setupPresence = (initial: string[]) => {
      vi.useFakeTimers(); setupHub('normal');
      const calls: { resolve: (v: List) => void; reject: (e: unknown) => void }[] = [], ids = signal<string[]>(initial);
      let presence!: (id: string) => DatasetPresence;
      mountRoot(() => { const datasets = new Resource<List>(() => new Promise<List>((resolve, reject) => void calls.push({ resolve, reject })), { poll: 5000 }); presence = datasetPresence(datasets, () => ids.get()); });
      flush(); const last = () => calls.at(-1)!, settle = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
      return { calls, ids, last, settle, at: (id: string) => (flush(), presence(id)), ok: async (l: string[]) => { last().resolve(l.map((id) => ({ id }))); await settle(); }, fail: async () => { last().reject(new Error('503')); await settle(); } };
    };
    const t1 = setupPresence([]); await t1.settle(); t1.ids.set(['ds_a', 'ds_b']); expect([t1.at('ds_a'), t1.at('ds_b'), t1.calls.length]).toEqual(['unknown', 'unknown', 1]);
    await t1.ok(['ds_a']); expect([t1.at('ds_a'), t1.at('ds_b'), t1.calls.length]).toEqual(['registered', 'unknown', 2]); await t1.ok(['ds_a']); expect(t1.at('ds_b')).toBe('removed');
    resetSubcase(); const t2 = setupPresence(['ds_a']); await t2.settle(); await t2.ok(['ds_a', 'ds_b']); expect([t2.at('ds_a'), t2.calls.length]).toEqual(['registered', 1]); t2.ids.set(['ds_a', 'ds_b']); expect(t2.at('ds_b')).toBe('registered'); await t2.settle(); expect(t2.calls).toHaveLength(1);
    resetSubcase(); const t3 = setupPresence(['ds_a']); await t3.settle(); for (const c of t3.calls) c.reject(new Error('503')); await t3.settle(); expect(t3.at('ds_a')).toBe('unknown'); await t3.settle(5000); await t3.ok(['ds_a']); expect(t3.at('ds_a')).toBe('registered'); await t3.settle(5000); expect(t3.at('ds_a')).toBe('registered'); const polls = t3.calls.length; await t3.ok([]); expect([t3.at('ds_a'), t3.calls.length]).toEqual(['removed', polls]);
    resetSubcase(); const t4 = setupPresence(['ds_old']); await t4.settle(); await t4.ok([]); await t4.ok([]); expect(t4.at('ds_old')).toBe('removed'); const before = t4.calls.length; t4.ids.set(['ds_new']); flush(); expect(t4.calls.length).toBe(before + 1); await t4.fail(); expect(t4.at('ds_new')).toBe('unknown'); await t4.settle(5000); expect(t4.calls.length).toBe(before + 2); await t4.settle(5000); expect(t4.calls.length).toBe(before + 2); await t4.ok(['ds_new']); expect(t4.at('ds_new')).toBe('registered');
    resetSubcase(); const t5 = setupPresence([]); await t5.settle(); await t5.ok([]); await t5.settle(5000); const early = t5.last(); t5.ids.set(['ds_new']); flush(); expect(t5.last()).toBe(early); early.resolve([]); await t5.settle(); expect([t5.at('ds_new'), t5.last() !== early]).toEqual(['unknown', true]); await t5.ok(['ds_new']); expect(t5.at('ds_new')).toBe('registered');
    resetSubcase(); const t6 = setupPresence(['ds_a', 'ds_b']); await t6.settle(); await t6.ok(['ds_a']); await t6.ok(['ds_a']); expect([t6.at('ds_a'), t6.at('ds_b')]).toEqual(['registered', 'removed']); await t6.settle(5000); await t6.fail(); expect([t6.at('ds_a'), t6.at('ds_b')]).toEqual(['registered', 'removed']);
  });

  it('renders MachineFoot GPU/CPU/cloud polling rules and AlsoRunning transient/partial/404/501/top-level errors', async () => {
    const mountFoot = async (edit: (r: Run) => Run = (r) => r, fakeTimers = false) => {
      if (fakeTimers) vi.useFakeTimers();
      const api = setupHub('normal'), base = (await api.runs()).find((r) => r.status === 'running')!, run = signal<Run>(edit(base)), sysSpy = vi.spyOn(api, 'system');
      const { target } = mountView(() => <MachineFoot run={run.get()} />); return { target, base, run, sysSpy };
    };
    for (const [edit, meters, firstRe, hasGpu] of [
      [(r) => ({ ...r, config: { ...r.config, device: 'gpu:0' } }), 3, /^GPU · /, true],
      [(r) => ({ ...r, device: 'cpu', config: { ...r.config, device: 'auto' } }), 2, /^CPU · \d+ threads$/, false],
      [(r) => ({ ...r, device: 'Some Other GPU (vulkan)', config: { ...r.config, device: 'gpu:99' } }), 2, /^CPU · /, false],
    ] as [(r: Run) => Run, number, RegExp, boolean][]) {
      resetSubcase(); const { target } = await mountFoot(edit), el = await until(() => q('.foot', target), 'foot');
      expect([qa('.meter', el).length, firstRe.test(q('.meter .m-label', el)?.textContent ?? ''), /GPU/.test(el.textContent ?? ''), hasGpu ? q('.meter .m-bar', el) !== null : true]).toEqual([meters, true, hasGpu, true]);
    }
    resetSubcase(); const f4 = await mountFoot((r) => ({ ...r, cloud: { provider: 'runpod' } as unknown as Run['cloud'] }), true); await tickFake(6500); expect([q('.foot', f4.target), f4.sysSpy.mock.calls.length]).toEqual([null, 0]);
    resetSubcase(); const f5 = await mountFoot((r) => r, true); await tickFake(2100); const callsBefore = f5.sysSpy.mock.calls.length;
    expect([q('.foot', f5.target) !== null, callsBefore >= 2]).toEqual([true, true]);
    f5.run.set({ ...f5.base, cloud: { provider: 'runpod' } as unknown as Run['cloud'] }); flush(); expect(q('.foot', f5.target)).toBeNull(); await tickFake(6500); expect(f5.sysSpy.mock.calls.length).toBe(callsBefore);

    const runningEntry = (base: BenchEntry, name: string, done: number, total: number): BenchEntry => ({ ...base, name, status: 'running', progress: { done, total, condition: null, severity: null } });
    const benchWithLoop = async (api: MockApi) => {
      const benches = await api.benches(), allLoops = await Promise.all(benches.map((b) => api.benchLoops(b.id))), idx = allLoops.findIndex((l) => l.length > 0), [bench, loop] = [benches[idx]!, allLoops[idx]![0]!];
      return { bench, runningLoop: { ...loop, status: 'running' as const, phase: 'labeling' as const, finished: null, verdict: null, generations: [loop.generations[0]!, { ...loop.generations[0]!, generation: 1, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null }] } };
    };
    const mountAlso = async (setup: (api: MockApi) => Promise<void> | void) => {
      resetSubcase(); const api = new MockApi('normal', 0), system = await api.system();
      const [oj, oc, oe, ol] = [api.labelJobs, api.cloudInstances, api.benchEntries, api.benchLoops]; await setup(api);
      if (api.labelJobs === oj) api.labelJobs = async () => []; if (api.cloudInstances === oc) api.cloudInstances = async () => []; if (api.benchEntries === oe) api.benchEntries = async () => []; if (api.benchLoops === ol) api.benchLoops = async () => [];
      setupHub(api); vi.useFakeTimers(); const { target } = mountView(() => <AlsoRunning system={system} />); await tickFake();
      return { api, target, rows: () => qa('.activity li', target), detail: () => q('.activity .detail', target), note: () => q('.activity .refresh-note', target), stale: () => q('.activity .stale-notice', target) };
    };

    let fail = false;
    const a1 = await mountAlso(async (api) => { const [b] = await api.benches(), [e] = await api.benchEntries(b!.id); api.benches = async () => [{ ...b!, active: true }]; api.benchEntries = async () => { if (fail) throw new ApiError(503, 'unavailable', 'busy'); return [runningEntry(e!, 'folo-n-best', 1479, 3219)]; }; });
    expect([a1.detail()?.textContent, a1.note()]).toEqual(['folo-n-best · 45%', null]);
    fail = true; await tickFake(5000); expect([a1.detail()?.textContent, a1.detail()?.classList.contains('truncate'), a1.note()?.textContent, a1.note()?.classList.contains('truncate'), a1.note()?.hasAttribute('data-fact'), a1.note()?.getAttribute('data-refresh-failed'), a1.target.textContent?.includes('An entry or a loop is running')]).toEqual(['folo-n-best · 45%', true, 'Refresh failed', false, true, 'true', false]);
    fail = false; await tickFake(5000); expect([a1.detail()?.textContent, a1.note()]).toEqual(['folo-n-best · 45%', null]);

    let failLoop = false, bName = '';
    const a2 = await mountAlso(async (api) => { const { bench, runningLoop } = await benchWithLoop(api); bName = bench.name; api.benches = async () => [{ ...bench, active: true }]; api.benchLoops = async () => { if (failLoop) throw new ApiError(500, 'internal', 'boom'); return [runningLoop]; }; });
    expect([a2.detail()?.textContent, a2.note()]).toEqual([`Labeling for gen 1 · ${bName}`, null]);
    failLoop = true; await tickFake(5000); expect([a2.detail()?.textContent, a2.note()?.textContent, a2.note()?.classList.contains('truncate')]).toEqual([`Labeling for gen 1 · ${bName}`, 'Refresh failed', false]);
    const src = readSource('src/routes/overview/LiveRunCard.tsx');
    for (const cssRule of ['grid-template-columns: 112px fit-content(45%) minmax(0, 1fr) auto;', 'flex-wrap: wrap;', 'white-space: normal;']) expect(src).toContain(cssRule);

    const a3 = await mountAlso(async (api) => { const [b] = await api.benches(); api.benches = async () => [{ ...b!, active: true }]; api.benchEntries = async () => { throw new ApiError(503, 'unavailable', 'entries down'); }; api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); }; });
    expect([a3.detail(), a3.note()?.textContent, a3.note()?.getAttribute('data-refresh-failed')]).toEqual([null, 'Could not refresh benchmark activity', 'true']);

    let mode: 'entries-fail-loop-ok' | 'both-fail-with-prior-loop' | 'entry-ok-loops-fail' = 'entries-fail-loop-ok';
    const a4 = await mountAlso(async (api) => { const { bench, runningLoop } = await benchWithLoop(api); bName = bench.name; const [e] = await api.benchEntries(bench.id); api.benches = async () => [{ ...bench, active: true }]; api.benchEntries = async () => { if (mode === 'entry-ok-loops-fail') return [runningEntry(e!, 'folo-s-best', 25, 100)]; throw new ApiError(503, 'unavailable', 'entries down'); }; api.benchLoops = async () => { if (mode === 'entries-fail-loop-ok') return [runningLoop]; throw new ApiError(503, 'unavailable', 'loops down'); }; });
    expect([a4.rows().length, a4.rows()[0]!.querySelector('.refresh-note')?.textContent, a4.rows()[1]!.querySelector('.detail')?.textContent, a4.rows()[1]!.querySelector('.refresh-note')]).toEqual([2, 'Could not refresh benchmark entries', `Labeling for gen 1 · ${bName}`, null]);
    mode = 'both-fail-with-prior-loop'; await tickFake(5000); expect([a4.rows().length, a4.rows()[0]!.querySelector('.refresh-note')?.textContent, a4.rows()[1]!.querySelector('.refresh-note')?.textContent]).toEqual([2, 'Could not refresh benchmark entries', 'Refresh failed']);
    a4.api.benchLoops = async () => { throw new ApiError(404, 'not_found', 'gone'); }; mode = 'entry-ok-loops-fail'; await tickFake(5000); expect([a4.rows().length, a4.rows()[0]!.querySelector('.detail')?.textContent, a4.rows()[0]!.querySelector('.refresh-note')]).toEqual([1, 'folo-s-best · 25%', null]);
    a4.api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); }; await tickFake(5000); expect([a4.rows().length, a4.rows()[0]!.querySelector('.detail')?.textContent, a4.rows()[0]!.querySelector('.refresh-note')?.textContent]).toEqual([1, 'folo-s-best · 25%', 'Could not refresh loops']);

    let missing = false;
    const a5 = await mountAlso(async (api) => { const { bench, runningLoop } = await benchWithLoop(api); const [e] = await api.benchEntries(bench.id); api.benches = async () => [{ ...bench, active: true }]; api.benchEntries = async () => { if (missing) throw new ApiError(404, 'not_found', 'removed'); return [runningEntry(e!, 'folo-n-best', 50, 100)]; }; api.benchLoops = async () => { if (missing) throw new ApiError(501, 'not_implemented', 'no loops'); return [runningLoop]; }; });
    expect(a5.rows()).toHaveLength(2); missing = true; await tickFake(5000); expect([a5.rows().length, a5.detail()?.textContent, a5.note()]).toEqual([1, 'An entry or a loop is running', null]);

    let [failBenches, failJobs, activeJob] = [true, true, false];
    const a6 = await mountAlso(async (api) => { const [b] = await api.benches(), [j] = await api.labelJobs(); api.benches = async () => { if (failBenches) throw new ApiError(503, 'unavailable', 'benches down'); return [{ ...b!, active: false }]; }; api.labelJobs = async () => (failJobs ? Promise.reject(new ApiError(503, 'unavailable', 'jobs down')) : activeJob ? [{ ...j!, status: 'running', run: { ...j!.run!, finished: null, total: 40, done: 12 } }] : []); });
    expect([a6.stale()?.textContent, a6.stale()?.getAttribute('data-refresh-failed')]).toEqual(['Could not refresh labeling jobs and benchmarks', 'true']);
    const fakeOffline = signal(true), offlineSpy = vi.spyOn(hub, 'offline', 'get').mockImplementation(() => fakeOffline.get());
    await tickFake(5000); expect(q('.activity', a6.target)).toBeNull(); fakeOffline.set(false); flush(); expect(a6.stale()?.textContent).toBe('Could not refresh labeling jobs and benchmarks'); offlineSpy.mockRestore();
    [failBenches, failJobs, activeJob] = [false, false, true]; await tickFake(5000); expect([a6.rows().length, a6.note(), a6.stale()]).toEqual([1, null, null]);
    failJobs = true; await tickFake(5000); expect([q('.activity li .refresh-note', a6.target)?.textContent, a6.stale()]).toEqual(['Refresh failed', null]);
    [failJobs, activeJob, failBenches] = [false, false, true]; await tickFake(5000); expect([a6.rows().length, a6.stale()?.textContent]).toEqual([0, 'Could not refresh benchmarks']);
    failBenches = false; await tickFake(5000); expect(q('.activity', a6.target)).toBeNull();
  });
});
