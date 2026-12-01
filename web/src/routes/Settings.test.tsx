// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { installEntryMemory, restoringScroll } from '$lib/shell/entryMemory';
import { focusRoute } from '$lib/shell/routeFocus';
import { tabHistory } from '$lib/tabHistory.testing';
import { undescribedFields } from '$lib/ui/fieldA11y';
import {
  btn,
  click,
  HEALTH,
  nextFrame,
  onTeardown,
  openRoute,
  paletteItems,
  q,
  qa,
  resetSubcase,
  saveRouteState,
  stubDescriptor,
  stubResizeObserver,
  teardownRoute,
  tickFake,
  typeIn,
  until,
} from './routeTestHarness.testing';
import Settings from './Settings';
import Throughput from './settings/Throughput';

beforeEach(saveRouteState);
afterEach(teardownRoute);

const openSettings = (opts: { path?: string; api?: Scenario | MockApi } = {}) =>
  openRoute(opts.path ?? '/settings', () => <Settings />, { api: opts.api ?? 'normal' });
const clickJump = (jump: HTMLElement, label: string, detail: number) => {
  qa('a', jump).find((a) => a.textContent === label)!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail }));
  flushSync();
};

describe('Settings', () => {
  it('gates Cloud section, handles System error + Retry, validates server URL a11y, and renders theme + capability remedies', async () => {
    const { target: tOff } = openSettings({ api: 'cloud-off' });
    const jOff = q<HTMLElement>('nav.jump', tOff)!;
    await until(() => jOff.textContent?.includes('System'), 'the System section');
    expect([qa('a', jOff).map((a) => a.textContent).includes('Cloud'), q('#cloud', tOff)]).toEqual([false, null]);

    // System failure with Retry recovery.
    const errApi = new MockApi('normal', 0);
    const realSys = errApi.system.bind(errApi);
    let fail = true;
    vi.spyOn(errApi, 'system').mockImplementation(() => (fail ? Promise.reject(new ApiError(500, 'internal', 'boom', null, 'GET /api/system')) : realSys()));
    const { target: tErr } = openSettings({ api: errApi });
    const panel = await until(() => q('#system .err', tErr), 'the error');
    expect([q('.title', panel)?.textContent, qa('nav.jump a', tErr).map((a) => a.textContent).includes('System')]).toEqual([
      'Could not load the system information', true,
    ]);
    fail = false;
    btn(panel, /Retry/).click();
    await until(() => q('#system', tErr) && !q('#system .err', tErr), 'the System section');

    // Server URL field a11y + Theme radio group.
    prefs.theme = 'light';
    const { target } = openSettings();
    const input = q<HTMLInputElement>('#server-url', target)!;
    expect([input.getAttribute('aria-describedby'), q('label[for="server-url"]', target)?.textContent, undescribedFields(target)]).toEqual([
      'server-url-hint', 'Server URL', [],
    ]);
    typeIn(input, 'ftp://x');
    const err = q('#server-url-error', target)!;
    expect([err.getAttribute('role'), err.textContent, input.getAttribute('aria-describedby'), input.getAttribute('aria-invalid')]).toEqual([
      'alert', 'The server URL must start with http:// or https://.', 'server-url-error', 'true',
    ]);

    const radios = () => qa<HTMLElement>('#appearance [role="radiogroup"][aria-label="Theme"] [role="radio"]', target);
    expect([
      radios().map((r) => r.textContent?.trim()),
      radios().map((r) => r.getAttribute('aria-checked')),
      q('#appearance .s-name', target)?.textContent,
      q('#appearance', target)?.textContent?.includes('Dark or light. The top bar and the command palette switch it too.'),
    ]).toEqual([['Dark', 'Light', 'System'], ['false', 'true', 'false'], 'Theme', true]);
    click(radios()[2]!);
    expect([prefs.theme, q('#appearance', target)?.textContent?.includes(`Follows your operating system, currently ${prefs.resolvedTheme}.`)]).toEqual(['system', true]);
    prefs.theme = 'dark'; flushSync();
    expect([radios().map((r) => r.getAttribute('aria-checked')), q('input[name="theme"], .theme .preview', target)]).toEqual([['true', 'false', 'false'], null]);

    // Capability remedies + folded driver report.
    const { target: tFix } = openSettings({ api: 'no-tensor-cores' });
    const fixes = await until(() => { const f = qa('#system .cap-fix', tFix); return f.length ? f : null; }, 'the System panel');
    const tc = fixes.find((f) => f.textContent?.includes('--tensor-cores'))!;
    expect([q('pre.line', tc)!.textContent, Boolean(q('button[aria-label="Copy command"]', tc))]).toEqual([
      "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores", true,
    ]);
    const report = q<HTMLDetailsElement>('#system details.report', tFix)!;
    const recs = qa('pre .rec', report);
    expect([report.open, Boolean(q('.copy-at button[aria-label="Copy driver report"]', report)), q('pre button', report), recs.length > 1, q('pre', report)!.textContent]).toEqual([
      false, true, null, true, recs.map((r) => r.textContent).join('\n'),
    ]);
  });

  it('jumps to sections, syncs ?section= without breaking held nav/passive scroll, handles palette/re-open/landing focus, and lets Back scroll win', async () => {
    const { target } = openSettings();
    const jump = q<HTMLElement>('nav.jump', target)!;
    await until(() => jump.textContent?.includes('System'), 'the System section');
    expect(qa('a', jump).map((a) => a.textContent)).toEqual([
      'Connection', 'Cloud', 'Appearance', 'Units', 'Keyboard shortcuts', 'System', 'Throughput', 'Diagnostics', 'About',
    ]);
    const scroll = vi.fn();
    q<HTMLElement>('#system', target)!.scrollIntoView = scroll;
    const heading = q<HTMLElement>('#system-title', target);
    expect(heading).not.toBeNull();
    const focus = vi.spyOn(heading!, 'focus');
    clickJump(jump, 'System', 1);
    expect(scroll).toHaveBeenCalledWith({ block: 'start' });
    expect(document.activeElement).toBe(heading);
    expect(heading!.getAttribute('tabindex')).toBe('-1');
    expect(focus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });
    clickJump(jump, 'System', 0);
    expect(focus).toHaveBeenLastCalledWith({ preventScroll: true });
    expect([q('a.on', jump)?.textContent, q('a.on', jump)?.getAttribute('aria-current'), location.hash, router.route.query.get('section')]).toEqual([
      'System', 'location', '#/settings?section=system', 'system',
    ]);

    // Explicit jump replaces ?section= in place; passive scroll leaves URL alone; palette re-jump focuses again.
    const go = vi.spyOn(router, 'go');
    const { target: t2 } = openSettings({ path: '/settings?section=cloud' });
    const entryBefore = router.entry;
    const j2 = q<HTMLElement>('nav.jump', t2)!;
    await until(() => j2.textContent?.includes('Cloud'), 'the Cloud section');
    const aboutScroll = vi.fn();
    q<HTMLElement>('#about', t2)!.scrollIntoView = aboutScroll;
    const aboutHead = q<HTMLElement>('#about-title', t2);
    expect(aboutHead).not.toBeNull();
    const aboutFocus = vi.spyOn(aboutHead!, 'focus');
    clickJump(j2, 'About', 1);
    await nextFrame();
    expect([location.hash, router.route.query.get('section'), router.entry, go.mock.calls.length]).toEqual([
      '#/settings?section=about', 'about', entryBefore, 1,
    ]);
    expect(document.activeElement).toBe(aboutHead);
    expect(go).toHaveBeenCalledWith('/settings?section=about', { replace: true });
    expect(aboutScroll).toHaveBeenCalledTimes(1);
    expect(aboutScroll).toHaveBeenCalledWith({ block: 'start' });
    expect(aboutFocus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });

    window.dispatchEvent(new Event('wheel')); window.dispatchEvent(new Event('scroll'));
    await nextFrame();
    expect([go.mock.calls.length, location.hash]).toEqual([1, '#/settings?section=about']);

    const unitsHead = q<HTMLElement>('#units-title', t2);
    expect(unitsHead).not.toBeNull();
    const unitsScroll = vi.fn();
    q<HTMLElement>('#units', t2)!.scrollIntoView = unitsScroll;
    const unitsFocus = vi.spyOn(unitsHead!, 'focus');
    clickJump(j2, 'Units', 0);
    await nextFrame();
    expect([location.hash, unitsFocus.mock.calls.length]).toEqual(['#/settings?section=units', 1]);
    expect(document.activeElement).toBe(unitsHead);
    expect(unitsFocus).toHaveBeenLastCalledWith({ preventScroll: true });
    window.dispatchEvent(new Event('wheel'));
    unitsHead!.blur();
    paletteItems({ cloud: true }).find((item) => item.id === 'settings-units')!.run();
    await nextFrame();
    expect(unitsScroll).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toBe(unitsHead);

    // Does not overwrite pending held navigation.
    const unhold = router.holdWhile((to) => to.name !== 'settings');
    onTeardown(unhold);
    router.go('/runs');
    expect([router.route.name, router.location.name, location.hash]).toEqual(['settings', 'runs', '#/runs']);
    go.mockClear();
    clickJump(j2, 'About', 1);
    expect([go.mock.calls.length, router.location.name, location.hash]).toEqual([0, 'runs', '#/runs']);
    unhold(); go.mockRestore();

    // Chosen section stays active until wheel, reopens same ?section= after bare page, and route landing skips scrollTo.
    const { target: t3 } = openSettings({ path: '/settings?section=system' });
    const j3 = q<HTMLElement>('nav.jump', t3)!;
    await until(() => q('a.on', j3)?.textContent === 'System', 'System chosen by URL');
    expect(q('a.on', j3)?.getAttribute('href')).toBe('#/settings?section=system');
    window.dispatchEvent(new Event('scroll')); await nextFrame();
    expect(q('a.on', j3)?.textContent).toBe('System');
    window.dispatchEvent(new Event('wheel'));
    await until(() => q('a.on', j3)?.textContent !== 'System', 'scroll-spy again');

    const jumps: string[] = [];
    stubDescriptor(HTMLElement.prototype, 'scrollIntoView', { value(this: HTMLElement) { jumps.push(this.id); }, writable: true });
    const protoFocus = vi.spyOn(HTMLElement.prototype, 'focus');
    const { target: tRe } = openSettings({ path: '/settings?section=system' });
    await until(() => jumps.length === 1, 'the first jump');
    const reHead = q<HTMLElement>('#system-title', tRe);
    expect(reHead).not.toBeNull();
    expect(jumps).toEqual(['system']);
    expect(document.activeElement).toBe(reHead);
    expect(protoFocus.mock.contexts.at(-1)).toBe(reHead);
    expect(protoFocus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });
    reHead!.blur();
    router.route = parse('#/settings'); flushSync(); await nextFrame();
    expect(jumps).toHaveLength(1);
    router.route = parse('#/settings?section=system');
    await until(() => jumps.length === 2, 'the second jump');
    expect(jumps).toEqual(['system', 'system']);
    expect(document.activeElement).toBe(reHead);

    const top = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const { target: tLand } = openSettings({ path: '/settings?section=units' });
    const uHead = q<HTMLElement>('#units-title', tLand);
    expect(uHead).not.toBeNull();
    expect(uHead!.hasAttribute('data-route-landing')).toBe(true);
    expect(focusRoute(tLand)).toBe(uHead);
    expect(document.activeElement).toBe(uHead);
    expect(top).not.toHaveBeenCalled();
  });

  it('gives Back scroll restoration precedence over ?section= even when late content resizes above', async () => {
    vi.useFakeTimers();
    sessionStorage.clear();
    const tab = tabHistory();
    router.go('/runs', { replace: true });
    let y = 0;
    const scroll = (to: number) => ((y = to), window.dispatchEvent(new Event('scroll')));
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => void scroll(to)) as unknown as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => 5000);
    const jumps: string[] = [];
    stubDescriptor(HTMLElement.prototype, 'scrollIntoView', { value(this: HTMLElement) { jumps.push(this.id); scroll(800); }, writable: true });
    const ro = stubResizeObserver();
    onTeardown(installEntryMemory());

    router.go('/settings?section=units');
    const first = openRoute('/settings?section=units', () => <Settings />, { api: 'normal', syncHistory: false });
    await tickFake(50);
    expect(jumps).toEqual(['units']);
    ro.trigger();
    expect(jumps).toEqual(['units', 'units']);
    window.dispatchEvent(new Event('wheel'));
    scroll(2000);
    router.go('/runs');
    first.unmount();

    tab.back();
    await tickFake(1);
    expect(router.route.query.get('section')).toBe('units');
    openRoute('/settings?section=units', () => <Settings />, { syncHistory: false });
    await tickFake(1000);
    expect([restoringScroll(), y]).toEqual([false, 2000]);
    ro.trigger();
    await tickFake(50);
    expect([jumps, y]).toEqual([['units', 'units'], 2000]);
  });
});

describe("Settings › System: FOLO's GPU memory (gpu_pool) and Throughput", () => {
  it('formats GPU pool units, syncs storage units, lists f16 tensor-core rows, and clears panels on refused server switch (R17)', async () => {
    prefs.units = 'binary';
    const { target } = openSettings();
    const row = await until(() => qa('#system .s-row', target).find((r) => q('.s-name', r)?.textContent === "FOLO's GPU memory"), 'GPU memory row');
    expect(qa('.pool .ui-meta > span', row).map((x) => x.textContent)).toEqual(['4.6 GiB in use', '901.1 MiB cached', 'peak 5.3 GiB']);
    const picked = () => q('#units [aria-checked="true"], #units [aria-pressed="true"]', target)?.textContent;
    expect(picked()).toMatch(/^Binary/);
    localStorage.setItem('folo.prefs', JSON.stringify({ ...JSON.parse(localStorage.getItem('folo.prefs')!), units: 'metric' }));
    window.dispatchEvent(new StorageEvent('storage', { key: 'folo.prefs' }));
    flushSync();
    expect([picked()?.startsWith('Metric'), q('#system .pool', target)?.textContent?.includes('GB')]).toEqual([true, true]);

    const { target: tEmp } = openSettings({ api: 'empty' });
    await until(() => q('#system', tEmp), 'the System panel');
    expect(tEmp.textContent).not.toContain("FOLO's GPU memory");

    // Throughput f16 with and without tensor cores.
    const tpApi = new MockApi('normal', 0);
    const table = await tpApi.throughput();
    const baseRow = table.inference.find((r) => r.device === table.device && r.precision === 'f32')!;
    const f16 = { ...baseRow, arch: 'folo-n' as const, imgsz: 640, precision: 'f16' as const, source: 'measured' as const, samples: 3 };
    tpApi.throughput = async () => ({ ...table, training: [], inference: [{ ...f16, tensor_cores: false }, { ...f16, tensor_cores: true, latency_ms: 2.5 }] });
    const { target: tTp } = openRoute('/settings', () => <Throughput />, { api: tpApi });
    const rows = await until(() => { const r = qa('table[aria-label="Predictions, end to end"] .tp-row', tTp); return r.length ? r : null; }, 'prediction rows');
    const col = (name: string) => qa('#throughput thead th', tTp).findIndex((th) => th.textContent?.trim() === name);
    const cells = (name: string) => rows.map((r) => qa('td', r)[col(name)]?.textContent?.trim());
    expect(cells('Precision')).toEqual(['f16', 'f16 · tensor cores']);
    expect(cells('Latency')).toEqual([expect.any(String), '2.50 ms']);

    // Switching to a token-refused server clears System, GPU pool, Throughput, and Cloud panels.
    resetSubcase();
    vi.useFakeTimers();
    const mockA = new MockApi('normal', 0);
    const [sysA, tpA] = await Promise.all([mockA.system(), mockA.throughput()]);
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.startsWith('http://127.0.0.1:17879')) {
        return url.endsWith('/api/health') ? Response.json(HEALTH) : Response.json({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, { status: 401 });
      }
      if (url.endsWith('/api/health')) return Response.json(HEALTH);
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url.endsWith('/api/system')) return Response.json(sysA);
      if (url.endsWith('/api/system/throughput')) return Response.json(tpA);
      if (url.endsWith('/api/cloud/providers')) return Response.json({ providers: [] });
      if (url.endsWith('/api/cloud/connections')) return Response.json({ connections: [] });
      if (url.endsWith('/api/cloud/instances')) return Response.json({ instances: [] });
      if (url.endsWith('/api/runs')) return Response.json({ runs: [] });
      return Response.json({});
    });
    prefs.serverUrl = 'http://127.0.0.1:17878';
    await hub.connect();
    const { target: tSw } = openRoute('/settings', () => <Settings />);
    await tickFake();
    expect([q('#system', tSw), q('#system .pool', tSw), q('#throughput', tSw)].every(Boolean)).toBe(true);
    typeIn(q<HTMLInputElement>('#server-url', tSw)!, 'http://127.0.0.1:17879');
    btn(tSw, /Save and reconnect/).click();
    await tickFake();
    expect([hub.mode, q('#connection .s-title', tSw)?.textContent?.includes('Not connected'), q('#system', tSw), q('#throughput', tSw), q('#cloud', tSw), q('#diagnostics', tSw)?.textContent?.includes('Not loaded')]).toEqual([
      'connecting', true, null, null, null, true,
    ]);
  });
});
