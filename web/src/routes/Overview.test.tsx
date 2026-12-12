// @vitest-environment happy-dom
// Overview against the mock server: shared shell run list (shell F13), Best models refresh (runs F4),
// server-switch isolation (review R4), cold-load dedup (#309), activity strip, focus recovery, and --token refusal.
import { flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { TOKEN_WALL } from '$lib/api/handshake';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import type { Run, SystemInfo } from '$lib/api/types';
import { deviceName } from '$lib/format';
import { parse, router } from '$lib/router';
import RunWatch from '$lib/shell/RunWatch.tsx';
import SidebarLive from '$lib/shell/SidebarLive';
import { watched } from '$lib/shell/runList';
import Overview from './Overview';
import {
  deferred,
  HEALTH,
  idleRuns,
  mountView,
  onTeardown,
  openRoute,
  q,
  qa,
  readSource,
  resetSubcase,
  setupHub,
  teardownRoute,
  tickFake,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (api: Scenario | MockApi = 'normal') => openRoute('/', () => <Overview />, { api });
const training = (t: HTMLElement, ready: (text: string) => boolean, what: string) =>
  until(() => { const s = q('.live', t)?.textContent ?? ''; return ready(s) ? s : null; }, what);
const txt = (sel: string, t: HTMLElement) => q(sel, t)?.textContent ?? '';

describe('Overview', () => {
  it('offers setup or a reversible demo, keeps boxes optional and survives a missing example image', async () => {
    const { target } = open('empty');
    const toggle = await until(() => q<HTMLInputElement>('figure input[role=switch]', target), 'example');
    expect(toggle.disabled).toBe(true);
    expect(q('figure .placeholder', target)).not.toBeNull();
    expect(q('figure .box', target)).toBeNull();
    q('figure img', target)!.dispatchEvent(new Event('load'));
    flush();
    expect(q('figure .placeholder', target)).toBeNull();
    expect(toggle.disabled).toBe(false);
    expect(toggle.checked).toBe(true);
    expect(qa<HTMLAnchorElement>('.ob-actions a', target).map((a) => a.hash)).toEqual(['#/datasets?add=folder', '#/datasets?add=synthetic']);
    toggle.click();
    flush();
    expect(toggle.checked).toBe(false);
    q('figure img', target)!.dispatchEvent(new Event('error'));
    flush();
    expect(q('figure', target)).toBeNull();
    expect(q('.ob-actions a', target)).not.toBeNull();

    const { target: offline } = open('error');
    const demo = await until(() => q<HTMLAnchorElement>('.demo a', offline), 'offline help');
    const link = new URL(demo.href);
    expect([link.origin, link.searchParams.get('mock'), link.searchParams.has('scenario')]).toEqual([location.origin, '1', false]);
    expect(txt('.err .cmd code', offline)).toBe('folo serve');
    expect(q('header a[href="#/runs/new"]', offline)).toBeNull();
    expect(q('.err a[href="#/settings?section=connection"]', offline)).not.toBeNull();
  });

  it('shows watched running/starting/only-run states, idle loading skeleton, and dataset names without raw ids', async () => {
    const runs = await idleRuns();
    const run = runs.find((r) => r.status === 'completed')!;
    const all = await new MockApi('normal', 0).datasets();
    const made = all.find((d) => d.id === run.config.dataset_id)!;

    watched.runs = runs.map((r) => (r.id === run.id ? { ...r, status: 'running' } : r));
    expect(await training(open('loading').target, (s) => s.includes(run.name), 'the run')).not.toContain('Nothing is training');

    watched.runs = runs.map((r) => (r.id === run.id ? { ...r, status: 'queued', queue_position: null, epoch: 0, step: 0, best: null } : r));
    const st = await training(open('loading').target, (s) => s.includes(run.name), 'the starting run');
    expect([st.includes('Starting'), st.includes('Queued')]).toEqual([true, false]);

    // Issue #328: never says "No runs yet" while the only run is training; loading uses idle skeleton.
    watched.runs = [{ ...run, status: 'running' }];
    const { target: t3 } = open('loading');
    await training(t3, (s) => s.includes(run.name), 'the only run');
    expect([txt('#recent-runs', t3).includes('No runs yet'), txt('#recent-runs', t3).includes('No other runs')]).toEqual([false, true]);
    watched.runs = undefined;
    const { target: t4 } = open('loading');
    expect([Boolean(q('.live .idle-sk', t4)), txt('.live', t4).includes('Epoch')]).toEqual([true, false]);

    // Dataset loading placeholder -> single retry -> removed label; newly created dataset resolves on retry without "(removed)".
    watched.runs = runs;
    const api = new MockApi('normal', 0);
    let answer: (v: typeof all) => void = () => {};
    api.datasets = () => new Promise((res) => (answer = res));
    const { target: tDs } = open(api);
    const recent = () => q('#recent-runs tbody', tDs)!;
    await until(() => qa('tr.link', recent()).length > 0, 'recent rows');
    expect([/ds_/.test(recent().textContent ?? ''), Boolean(q('.ds .sk', recent()))]).toEqual([false, true]);
    const first = answer;
    first(all.filter((d) => d.id !== run.config.dataset_id));
    await until(() => answer !== first, 'second datasets read');
    expect(recent().textContent).not.toContain('(removed)');
    answer(all.filter((d) => d.id !== run.config.dataset_id));
    await until(() => recent().textContent?.includes(`${run.dataset!.name} (removed)`), 'removed label');
    expect(recent().textContent).not.toMatch(/ds_/);

    let reads = 0;
    const api2 = new MockApi('normal', 0);
    api2.datasets = async () => (++reads === 1 ? all.filter((d) => d.id !== made.id) : all);
    watched.runs = runs;
    const { target: tNew } = open(api2);
    await until(() => reads === 2 && txt('#datasets', tNew).includes(made.name), 'new dataset');
    expect([txt('#recent-runs tbody', tNew).includes(made.name), txt('#recent-runs tbody', tNew).includes('(removed)')]).toEqual([true, false]);
    watched.runs = [...runs];
    flush();
    expect(reads).toBe(2);
  });

  it('names run-list failures, isolates server switches (R4), and deduplicates cold-load requests (#309)', async () => {
    const failApi = new MockApi('normal', 0);
    failApi.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    const { target } = open(failApi);
    await until(() => target.textContent?.includes('Could not load recent runs') && q('#best-models .unranked', target), 'failure state');
    expect([target.textContent?.includes('Could not check what is training'), target.textContent?.includes('Could not load this')]).toEqual([true, false]);
    expect(txt('#best-models .unranked', target)).toMatch(/not ranked: could not load runs\.$/);

    // Server A running -> switch to Server B failing clears Server A immediately.
    const runs = await idleRuns();
    const run = { ...runs.find((r) => r.status === 'completed')!, name: 'only-on-server-a', status: 'running' as const };
    const a = new MockApi('normal', 0);
    a.runs = async () => runs.map((r) => (r.id === run.id ? run : r));
    watched.runs = undefined; watched.since = null; watched.source = undefined;
    const { target: shell } = openRoute('/', () => (<><RunWatch /><SidebarLive collapsed={false} /></>), { api: a });
    await until(() => shell.textContent?.includes(run.name), 'server A run');
    const b = new MockApi('normal', 0);
    b.runs = () => Promise.reject(new ApiError(500, 'internal', 'the run index could not be read'));
    hub.api = b; hub.epoch++; flush();
    expect([watched.runs, shell.textContent?.includes(run.name)]).toEqual([undefined, false]);
    const { target: tB } = openRoute('/', () => <Overview />, { api: b, replace: false });
    await until(() => tB.textContent?.includes('Could not load recent runs') && tB.textContent?.includes('Could not check what is training'), 'server B error');
    expect([tB.textContent?.includes(run.name), shell.textContent?.includes(run.name)]).toEqual([false, false]);

    // Cold-load dedup (#309): one runs call and one system call across RunWatch + Overview.
    resetSubcase();
    vi.useFakeTimers();
    const cApi = new MockApi('normal', 0);
    const held = deferred();
    const list = cApi.runs.bind(cApi);
    const runsSpy = vi.spyOn(cApi, 'runs').mockImplementation(async () => (await held.promise, list()));
    const sysSpy = vi.spyOn(cApi, 'system');
    watched.runs = undefined; watched.since = null; watched.source = undefined;
    openRoute('/', () => <RunWatch />, { api: cApi });
    await tickFake();
    expect(runsSpy).toHaveBeenCalledTimes(1);
    const { target: tCold } = mountView(() => <Overview />);
    await tickFake();
    expect(sysSpy).toHaveBeenCalledTimes(1);
    held.resolve();
    const foot = () => q('footer[aria-label="Machine"]', tCold);
    for (let i = 0; i < 100 && !foot(); i++) await tickFake();
    expect([Boolean(foot()), runsSpy.mock.calls.length, sysSpy.mock.calls.length]).toEqual([true, 1, 1]);
  });

  it('handles empty/singular datasets, onboarding states, and activity strip entries (labeling, bench, loop, stuck cloud)', async () => {
    watched.runs = await idleRuns();
    const emptyDs = new MockApi('normal', 0);
    emptyDs.datasets = async () => [];
    const { target: t0 } = open(emptyDs);
    const links = await until(() => {
      const f = qa<HTMLAnchorElement>('.live a, #datasets a', t0).filter((a) => a.textContent?.includes('Add dataset'));
      return f.length >= 2 ? f : null;
    }, 'empty dataset links');
    expect(links.every((a) => a.getAttribute('href') === '#/datasets?add=folder')).toBe(true);
    expect(txt('.live', t0)).not.toContain('New run');

    // Singular counts (1 image, 1 class).
    const oneApi = new MockApi('normal', 0);
    const one = { ...(await oneApi.datasets())[0]!, classes: ['part'], splits: { train: 1, val: 0, test: 0 } };
    oneApi.datasets = async () => [one]; oneApi.dataset = async () => one;
    const { target: t1 } = open(oneApi);
    const card1 = await until(() => q('#datasets li.card[data-id]', t1), 'singular card');
    expect([card1.textContent?.includes('1 image'), card1.textContent?.includes('1 class'), /1 (images|classes)/.test(card1.textContent ?? '')]).toEqual([true, true, false]);

    // Delayed /api/system holds onboarding labeling line; published-only models still show onboarding.
    const obApi = new MockApi('empty', 0);
    const sysHold = deferred<SystemInfo>();
    const realSys = obApi.system.bind(obApi);
    obApi.system = () => sysHold.promise;
    watched.runs = undefined;
    const { target: tOb } = open(obApi);
    const line = await until(() => q<HTMLElement>('.onboard .ob-alt', tOb), 'first-run card');
    expect([line.classList.contains('held'), line.getAttribute('aria-hidden'), q('a', line)]).toEqual([true, 'true', null]);
    sysHold.resolve(await realSys());
    const labelLink = await until(() => q<HTMLAnchorElement>('.onboard .ob-alt:not(.held) a', tOb), 'labeling link');
    expect([labelLink.textContent, labelLink.getAttribute('href')]).toEqual(['Label them with an agent', '#/datasets/label']);

    const pubApi = new MockApi('empty', 0);
    const [m] = await new MockApi('normal', 0).models();
    pubApi.models = async () => [{ ...m!, id: 'folo-n-coco', name: 'folo-n-coco', run_id: null, source: 'published' }];
    const { target: tPub } = open(pubApi);
    await until(() => q('.onboard', tPub), 'onboarding with published weights');

    // Activity strip: active labeling + bench -> idle disappears -> active loop -> stuck cloud instance.
    watched.runs = await idleRuns();
    const actApi = new MockApi('normal', 0);
    const [[job], [bench]] = await Promise.all([actApi.labelJobs(), actApi.benches()]);
    const [entry] = await actApi.benchEntries(bench!.id);
    actApi.labelJobs = async () => [{ ...job!, status: 'running', run: { ...job!.run!, finished: null, total: 40, done: 12 } }];
    actApi.benches = async () => [{ ...bench!, active: true }];
    actApi.benchEntries = async () => [{ ...entry!, name: 'folo-n-best', status: 'running', progress: { done: 1479, total: 3219, condition: null, severity: null } }];
    const { target: tAct } = open(actApi);
    const strip = await until(() => (txt('.activity', tAct).includes('folo-n-best · 45%') ? q('.activity', tAct) : null), 'activity strip');
    expect([strip.textContent?.includes(bench!.name), strip.textContent?.includes(job!.name), strip.textContent?.includes('12 of 40 images'), q('a', strip)!.getAttribute('href')]).toEqual([
      true, true, true, `#/datasets/label/${job!.id}`,
    ]);

    const answers: Promise<unknown>[] = [];
    actApi.labelJobs = () => (answers[0] = Promise.resolve([{ ...job!, status: 'idle' as const }]));
    actApi.benches = () => (answers[1] = Promise.resolve([{ ...bench!, active: false }]));
    const { target: tIdle } = open(actApi);
    await until(() => answers.filter(Boolean).length === 2, 'idle lists');
    await Promise.all(answers); flush();
    expect(q('.activity', tIdle)).toBeNull();

    const loopApi = new MockApi('normal', 0);
    const benches = await loopApi.benches();
    const loops = await Promise.all(benches.map((x) => loopApi.benchLoops(x.id)));
    const bWithLoop = benches[loops.findIndex((l) => l.length > 0)]!;
    const loop = loops.find((l) => l.length > 0)![0]!;
    loopApi.labelJobs = async () => []; loopApi.benches = async () => [{ ...bWithLoop, active: true }]; loopApi.benchEntries = async () => [];
    const gen1 = { ...loop.generations[0]!, generation: 1, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null };
    loopApi.benchLoops = async () => [{ ...loop, status: 'running', phase: 'labeling', finished: null, verdict: null, generations: [loop.generations[0]!, gen1] }];
    const { target: tLoop } = open(loopApi);
    const lStrip = await until(() => (txt('.activity', tLoop).includes(loop.name) ? q('.activity', tLoop) : null), 'loop strip');
    expect([lStrip.textContent?.includes('Labeling for gen 1'), lStrip.textContent?.includes('An entry or a loop is running'), qa('a', lStrip).map((a) => a.getAttribute('href'))]).toEqual([
      true, false, [`#/benchmarks/${bWithLoop.id}/loops/${loop.id}`],
    ]);

    const cApi = new MockApi('normal', 0);
    cApi.labelJobs = async () => []; cApi.benches = async () => [];
    const [inst] = await new MockApi('cloud-trouble', 0).cloudInstances();
    const stuck = { ...inst!, status: 'terminating' as const, error: 'the provider did not answer (502)' };
    cApi.cloudInstances = async () => [stuck, { ...stuck, id: 'ci_gone', name: 'gone', status: 'terminated' as const, error: null }];
    const { target: tC } = open(cApi);
    const cStrip = await until(() => (txt('.activity', tC).includes(stuck.name) ? q('.activity', tC) : null), 'cloud strip');
    expect([cStrip.textContent?.includes('Termination not confirmed: it may still be billed'), cStrip.textContent?.includes('gone'), q('a', cStrip)!.getAttribute('href')]).toEqual([
      true, false, '#/settings?section=cloud',
    ]);
  });

  it('refetches Best models on run end/delete, checks UNIFIED §4 layout & >6 datasets footnote, and renders local/cloud/CPU live cards', async () => {
    const runs = await idleRuns();
    const run = runs.find((r) => r.status === 'completed')!;
    const api = new MockApi('normal', 0);
    const models = vi.spyOn(api, 'models');
    const list = runs.map((r) => (r.id === run.id ? { ...r, status: 'running' as const } : r));
    watched.runs = list;
    const { target } = open(api);
    await training(target, (t) => t.includes(run.name), 'the run');
    await until(() => models.mock.calls.length === 1, 'initial models');
    watched.runs = [...list]; flush();
    expect(models).toHaveBeenCalledTimes(1);
    watched.runs = list.map((r) => (r.id === run.id ? { ...r, status: 'completed' } : r)); flush();
    expect(models).toHaveBeenCalledTimes(2);
    await training(target, (t) => t.includes('Nothing is training'), 'empty slot');
    watched.runs = list.filter((r) => r.id !== run.id); flush();
    expect(models).toHaveBeenCalledTimes(3);

    // Header facts, Best models table, Datasets cards, responsive CSS, and >6 datasets footnote.
    watched.runs = await idleRuns();
    const apiN = new MockApi('normal', 0);
    const [ds, ms] = await Promise.all([apiN.datasets(), apiN.models()]);
    const { target: tN } = open(apiN);
    const table = await until(() => {
      const t = q('#best-models table[aria-label="Best models"]', tN);
      return t?.querySelector('tbody tr') && q('#datasets li.card[data-id]', tN) ? t : null;
    }, 'lists');
    const row = q('tbody tr', table)!;
    expect([
      txt('.facts', tN),
      qa<HTMLAnchorElement>('header a', tN).find((a) => a.textContent?.trim() === 'New run')?.getAttribute('href'),
      qa('thead th', table).map((th) => th.textContent),
      qa('td', row).length,
      qa('#datasets li.card[data-id]', tN).length,
      Boolean(q('td.ds .ds-name', row)),
    ]).toEqual([`${ds.length} datasets · ${ms.length} models · nothing training`, '#/runs/new', ['Dataset', 'Best model', 'mAP50-95'], 3, Math.min(4, ds.length), true]);
    expect(q('td a.name', row)?.getAttribute('href')).toMatch(/^#\/models\//);
    expect(readSource('src/routes/Overview.tsx')).toMatch(/@media \(min-width: 1280px\) \{[^@]*grid-template-columns: minmax\(0, 2fr\) minmax\(380px, 1fr\);/);
    const narrow = readSource('src/routes/overview/BestModels.tsx').match(/@container \(max-width: 479\.98px\) \{([\s\S]*?)\n {2}\}/)![1]!;
    expect([narrow.includes('.ds-line'), /white-space: normal|overflow-wrap/.test(narrow)]).toEqual([true, false]);

    const api9 = new MockApi('normal', 0);
    const [[d0], [m0]] = await Promise.all([api9.datasets(), api9.models()]);
    const datasets = Array.from({ length: 9 }, (_, i) => ({ ...d0!, id: `ds_t${i}`, name: `set ${i}` }));
    const runs9 = datasets.map((d, i) => ({ ...runs[0]!, id: `run_t${i}`, name: `run ${i}`, status: 'completed' as const, config: { ...runs[0]!.config, dataset_id: d.id }, dataset: { name: d.name, classes: d.classes } }));
    api9.datasets = async () => datasets;
    api9.dataset = async (id: string) => datasets.find((d) => d.id === id)!;
    api9.models = async () => [
      ...runs9.map((r, i) => ({ ...m0!, id: `m_t${i}`, name: `${r.name}-best`, run_id: r.id, source: 'run' as const })),
      { ...m0!, id: 'folo-n-coco', name: 'folo-n-coco', run_id: null, source: 'published' as const },
    ];
    watched.runs = runs9;
    const { target: t9 } = open(api9);
    expect(await until(() => q('#best-models .unranked', t9)?.textContent, 'Best models footnote')).toBe(
      '3 more datasets in All models. 1 model trained elsewhere (imported or downloaded) is not ranked.',
    );

    // Local, cloud, and CPU live run cards.
    watched.runs = undefined;
    const locApi = new MockApi('normal', 0);
    const [locRuns, sys] = await Promise.all([locApi.runs(), locApi.system()]);
    const running = locRuns.find((r) => r.status === 'running')!;
    const { target: tLoc } = open(locApi);
    const card = await until(() => (q('.live .card .foot', tLoc) && q('.live .card .legend', tLoc) ? q('.live .card', tLoc) : null), 'local live panel');
    expect([
      q('header h2', card)?.textContent,
      Boolean(q('header .rail[role=progressbar]', card)),
      qa('.kpis .tile .label', card).map((l) => l.textContent),
      q('header .meta', card)?.textContent?.includes(deviceName(running.device)),
      q('.foot', card)?.textContent?.includes(`CPU · ${sys.cpu.threads} threads`),
      q('.foot', card)?.textContent?.includes('Memory'),
      qa('.legend li .name', card).map((n) => n.textContent),
    ]).toEqual([running.name, true, ['Epoch', 'mAP50-95 · latest', 'Throughput', 'Time left'], true, true, true, ['mAP50-95', 'mAP50', 'best']]);
    expect(q('.kpis .tile .sub', card)?.textContent).toMatch(/^\d+% complete$/);
    const ranges = qa<HTMLButtonElement>('[aria-label="Chart range"] [role=radio]', card);
    expect(ranges.map((b) => [b.textContent, b.getAttribute('aria-checked')])).toEqual([['So far', 'true'], [`All ${running.epochs}`, 'false']]);
    ranges[1]!.click();
    flush();
    expect(ranges.map((b) => b.getAttribute('aria-checked'))).toEqual(['false', 'true']);

    const clApi = new MockApi('cloud-training', 0);
    const clRuns = await clApi.runs();
    const cloud = clRuns.find((r) => r.id === 'run_c7b1')!;
    watched.runs = clRuns.map((r) => (r.id === cloud.id ? r : ['running', 'queued'].includes(r.status) ? { ...r, status: 'completed', queue_position: null } : r));
    const { target: tCl } = open(clApi);
    const clCard = await until(() => (q('.live .card header h2', tCl)?.textContent === cloud.name && q('.live .card .legend', tCl) ? q('.live .card', tCl) : null), 'cloud run');
    expect(q('header .meta', clCard)?.textContent).toContain('RTX 4090');
    await new Promise((ok) => setTimeout(ok, 50)); flush();
    expect(q('.foot', clCard)).toBeNull();

    const cpuApi = new MockApi('normal', 0);
    const nRuns = await cpuApi.runs();
    const rLive = nRuns.find((r) => r.status === 'running')!;
    const cpu: Run = { ...rLive, device: 'AMD Ryzen 9 7950X (cpu)', config: { ...rLive.config, device: 'cpu' } };
    const getRun = cpuApi.run.bind(cpuApi);
    cpuApi.run = (id, ...rest) => (id === cpu.id ? Promise.resolve(cpu) : getRun(id, ...rest));
    cpuApi.system = () => Promise.reject(new Error('down'));
    watched.runs = nRuns.map((r) => (r.id === cpu.id ? cpu : r));
    const { target: tCpu } = open(cpuApi);
    const cpuCard = await until(() => (q('.live .card .legend', tCpu) ? q('.live .card', tCpu) : null), 'CPU live panel');
    expect([q('header .meta', cpuCard)?.textContent?.includes('Ryzen 9 7950X'), q('.foot', cpuCard)]).toEqual([true, null]);
  });

  it('keeps keyboard focus inside the Training slot across live swaps/idle and recovers from cold --token refusal (R17)', async () => {
    const runs = await idleRuns();
    const [first, second] = runs;
    watched.runs = runs.map((r) => (r.id === first!.id ? { ...r, status: 'running' as const } : r));
    const { target } = open('normal');
    await training(target, (t) => t.includes(first!.name), 'first live run');
    const cta = () => q<HTMLAnchorElement>('.live .cta a', target)!;
    cta().focus();
    cta().dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(document.activeElement).toBe(cta());
    cta().dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null }));
    watched.runs = runs.map((r) => (r.id === second!.id ? { ...r, status: 'running' as const } : r)); flush();
    await training(target, (t) => t.includes(second!.name), 'second live run');
    await until(() => document.activeElement === cta() && cta().getAttribute('href') === `#/runs/${second!.id}`, 'focus on second CTA');
    watched.runs = runs; flush();
    await training(target, (t) => t.includes('Nothing is training'), 'idle training panel');
    await until(() => document.activeElement === q('h1[data-route-focus]', target), 'focus on route heading');

    // Cold-loaded --token refusal with Retry recovery.
    resetSubcase();
    vi.useFakeTimers();
    let needsToken = true;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/health')) return Response.json(HEALTH);
      if (needsToken) return Response.json({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, { status: 401 });
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url.endsWith('/api/runs')) return Response.json({ runs: [] });
      if (url.endsWith('/api/models')) return Response.json({ models: [] });
      if (url.endsWith('/api/datasets')) return Response.json({ datasets: [] });
      if (url.endsWith('/api/system')) return Response.json({ version: '0.1.0', cpu: { name: 'CPU', cores: 4 }, gpus: [], memory_bytes: 0, features: [] });
      return Response.json({});
    });
    watched.runs = undefined; watched.since = null; watched.source = undefined;
    router.route = parse('#/');
    const connecting = hub.connect();
    const { target: tTok } = mountView(() => <Overview />);
    onTeardown(() => { hub.mode = 'mock'; });
    await connecting; flush();
    expect([
      hub.mode, hub.refused, Boolean(q('.live .err', tTok)), q('#recent-runs', tTok), q('#best-models', tTok),
      txt('.live .err .msg', tTok).includes('folo serve --token'), txt('.page .facts', tTok),
      qa('.live .err .acts button, .live .err .acts a', tTok).map((el) => el.textContent?.trim()),
    ]).toEqual(['connecting', TOKEN_WALL, true, null, null, true, 'Not connected', ['Connection settings', 'Retry']]);
    expect(q('.live .err .acts a.primary', tTok)?.getAttribute('href')).toBe('#/settings?section=connection');
    expect(txt('.live .err .hint', tTok)).toContain('allows access from Studio');
    expect(q('.live .err .cmd', tTok)).toBeNull();
    needsToken = false;
    const retryBtn = q<HTMLButtonElement>('.live .err .acts button', tTok)!;
    retryBtn.focus();
    retryBtn.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    retryBtn.click();
    await tickFake();
    await until(() => hub.mode === 'live' && q('.live .err', tTok) === null, 'recovered live mode');
    expect(document.activeElement).not.toBe(document.body);
  });
});
