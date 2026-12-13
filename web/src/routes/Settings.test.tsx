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
  btn, click, HEALTH, nextFrame, onTeardown, openRoute, paletteItems, q, qa, resetSubcase,
  saveRouteState, stubDescriptor, stubResizeObserver, teardownRoute, tickFake, typeIn, until,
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
function spySection(root: HTMLElement, id: string) {
  const scroll = vi.fn();
  q<HTMLElement>(`#${id}`, root)!.scrollIntoView = scroll;
  const head = q<HTMLElement>(`#${id}-title`, root)!;
  expect(head).not.toBeNull();
  return { head, scroll, focus: vi.spyOn(head, 'focus') };
}

describe('Settings', () => {
  it('gates Cloud section, handles System error + Retry, validates server URL a11y, and renders theme + capability remedies', async () => {
    const { target: tOff } = openSettings({ api: 'cloud-off' }), jOff = q<HTMLElement>('nav.jump', tOff)!;
    await until(() => jOff.textContent?.includes('System'), 'the System section');
    expect([qa('a', jOff).map((a) => a.textContent).includes('Cloud'), q('#cloud', tOff)]).toEqual([false, null]);

    const errApi = new MockApi('normal', 0), realSys = errApi.system.bind(errApi);
    let fail = true;
    vi.spyOn(errApi, 'system').mockImplementation(() => (fail ? Promise.reject(new ApiError(500, 'internal', 'boom', null, 'GET /api/system')) : realSys()));
    const { target: tErr } = openSettings({ api: errApi });
    const panel = await until(() => q('#system .err', tErr), 'the error');
    expect([q('.title', panel)?.textContent, qa('nav.jump a', tErr).map((a) => a.textContent).includes('System')]).toEqual(['Could not load the system information', true]);
    fail = false; btn(panel, /Retry/).click();
    await until(() => q('#system', tErr) && !q('#system .err', tErr), 'the System section');

    prefs.theme = 'light';
    const { target } = openSettings(), input = q<HTMLInputElement>('#server-url', target)!;
    expect([input.getAttribute('aria-describedby'), q('label[for="server-url"]', target)?.textContent, undescribedFields(target)]).toEqual(['server-url-hint', 'Server URL', []]);
    typeIn(input, 'ftp://x');
    const err = q('#server-url-error', target)!;
    expect([err.getAttribute('role'), err.textContent, input.getAttribute('aria-describedby'), input.getAttribute('aria-invalid')]).toEqual(['alert', 'The server URL must start with http:// or https://.', 'server-url-error', 'true']);

    const radios = () => qa<HTMLElement>('#appearance [role="radiogroup"][aria-label="Theme"] [role="radio"]', target);
    expect([radios().map((r) => r.textContent?.trim()), radios().map((r) => r.getAttribute('aria-checked')), q('#appearance .s-name', target)?.textContent, q('#appearance', target)?.textContent?.includes('Dark or light. The top bar and the command palette switch it too.')])
      .toEqual([['Dark', 'Light', 'System'], ['false', 'true', 'false'], 'Theme', true]);
    click(radios()[2]!);
    expect([prefs.theme, q('#appearance', target)?.textContent?.includes(`Follows your operating system, currently ${prefs.resolvedTheme}.`)]).toEqual(['system', true]);
    prefs.theme = 'dark'; flushSync();
    expect([radios().map((r) => r.getAttribute('aria-checked')), q('input[name="theme"], .theme .preview', target)]).toEqual([['true', 'false', 'false'], null]);

    const { target: tFix } = openSettings({ api: 'no-tensor-cores' });
    const fixes = await until(() => { const f = qa('#system .cap-fix', tFix); return f.length ? f : null; }, 'the System panel');
    const tc = fixes.find((f) => f.textContent?.includes('--tensor-cores'))!;
    expect([q('pre.line', tc)!.textContent, Boolean(q('button[aria-label="Copy command"]', tc))]).toEqual(["$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores", true]);
    const report = q<HTMLDetailsElement>('#system details.report', tFix)!, recs = qa('pre .rec', report);
    expect([report.open, Boolean(q('.copy-at button[aria-label="Copy driver report"]', report)), q('pre button', report), recs.length > 1, q('pre', report)!.textContent])
      .toEqual([false, true, null, true, recs.map((r) => r.textContent).join('\n')]);
  });

  it('jumps to sections, syncs ?section= without breaking held nav/passive scroll, handles palette/re-open/landing focus, and lets Back scroll win', async () => {
    const { target } = openSettings(), jump = q<HTMLElement>('nav.jump', target)!;
    await until(() => jump.textContent?.includes('System'), 'the System section');
    expect(qa('a', jump).map((a) => a.textContent)).toEqual(['Connection', 'Cloud', 'Appearance', 'Units', 'Keyboard shortcuts', 'System', 'Throughput', 'Diagnostics', 'About']);
    const sys = spySection(target, 'system');
    clickJump(jump, 'System', 1);
    expect(sys.scroll).toHaveBeenCalledWith({ block: 'start' });
    expect([document.activeElement, sys.head.getAttribute('tabindex')]).toEqual([sys.head, '-1']);
    expect(sys.focus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });
    clickJump(jump, 'System', 0);
    expect(sys.focus).toHaveBeenLastCalledWith({ preventScroll: true });
    expect([q('a.on', jump)?.textContent, q('a.on', jump)?.getAttribute('aria-current'), location.hash, router.route.query.get('section')]).toEqual(['System', 'location', '#/settings?section=system', 'system']);

    const go = vi.spyOn(router, 'go');
    const { target: t2 } = openSettings({ path: '/settings?section=cloud' }), entryBefore = router.entry, j2 = q<HTMLElement>('nav.jump', t2)!;
    await until(() => j2.textContent?.includes('Cloud'), 'the Cloud section');
    const about = spySection(t2, 'about');
    clickJump(j2, 'About', 1);
    await nextFrame();
    expect([location.hash, router.route.query.get('section'), router.entry, go.mock.calls.length, document.activeElement]).toEqual(['#/settings?section=about', 'about', entryBefore, 1, about.head]);
    expect(go).toHaveBeenCalledWith('/settings?section=about', { replace: true });
    expect(about.scroll).toHaveBeenCalledTimes(1);
    expect(about.scroll).toHaveBeenCalledWith({ block: 'start' });
    expect(about.focus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });

    window.dispatchEvent(new Event('wheel')); window.dispatchEvent(new Event('scroll'));
    await nextFrame();
    expect([go.mock.calls.length, location.hash]).toEqual([1, '#/settings?section=about']);

    const units = spySection(t2, 'units');
    clickJump(j2, 'Units', 0);
    await nextFrame();
    expect([location.hash, units.focus.mock.calls.length, document.activeElement]).toEqual(['#/settings?section=units', 1, units.head]);
    expect(units.focus).toHaveBeenLastCalledWith({ preventScroll: true });
    window.dispatchEvent(new Event('wheel')); units.head.blur();
    paletteItems({ cloud: true }).find((item) => item.id === 'settings-units')!.run();
    await nextFrame();
    expect([units.scroll.mock.calls.length, document.activeElement]).toEqual([2, units.head]);

    const unhold = router.holdWhile((to) => to.name !== 'settings');
    onTeardown(unhold);
    router.go('/runs');
    expect([router.route.name, router.location.name, location.hash]).toEqual(['settings', 'runs', '#/runs']);
    go.mockClear(); clickJump(j2, 'About', 1);
    expect([go.mock.calls.length, router.location.name, location.hash]).toEqual([0, 'runs', '#/runs']);
    unhold(); go.mockRestore();

    const { target: t3 } = openSettings({ path: '/settings?section=system' }), j3 = q<HTMLElement>('nav.jump', t3)!;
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
    const reHead = q<HTMLElement>('#system-title', tRe)!;
    expect([reHead !== null, jumps, document.activeElement === reHead, protoFocus.mock.contexts.at(-1) === reHead]).toEqual([true, ['system'], true, true]);
    expect(protoFocus).toHaveBeenLastCalledWith({ preventScroll: true, focusVisible: false });
    reHead.blur();
    router.route = parse('#/settings'); flushSync(); await nextFrame();
    expect(jumps).toHaveLength(1);
    router.route = parse('#/settings?section=system');
    await until(() => jumps.length === 2, 'the second jump');
    expect([jumps, document.activeElement === reHead]).toEqual([['system', 'system'], true]);

    const top = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const { target: tLand } = openSettings({ path: '/settings?section=units' }), uHead = q<HTMLElement>('#units-title', tLand)!;
    expect([uHead !== null, uHead.hasAttribute('data-route-landing'), focusRoute(tLand) === uHead, document.activeElement === uHead, top.mock.calls.length]).toEqual([true, true, true, true, 0]);
  });

  it('gives Back scroll restoration precedence over ?section= even when late content resizes above', async () => {
    vi.useFakeTimers(); sessionStorage.clear();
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
    await tickFake(50); expect(jumps).toEqual(['units']);
    ro.trigger(); expect(jumps).toEqual(['units', 'units']);
    window.dispatchEvent(new Event('wheel')); scroll(2000); router.go('/runs'); first.unmount();

    tab.back(); await tickFake(1);
    expect(router.route.query.get('section')).toBe('units');
    openRoute('/settings?section=units', () => <Settings />, { syncHistory: false });
    await tickFake(1000); expect([restoringScroll(), y]).toEqual([false, 2000]);
    ro.trigger(); await tickFake(50);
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
    window.dispatchEvent(new StorageEvent('storage', { key: 'folo.prefs' })); flushSync();
    expect([picked()?.startsWith('Metric'), q('#system .pool', target)?.textContent?.includes('GB')]).toEqual([true, true]);

    const { target: tEmp } = openSettings({ api: 'empty' });
    await until(() => q('#system', tEmp), 'the System panel');
    expect(tEmp.textContent).not.toContain("FOLO's GPU memory");

    const tpApi = new MockApi('normal', 0), table = await tpApi.throughput();
    const baseRow = table.inference.find((r) => r.device === table.device && r.precision === 'f32')!;
    const f16 = { ...baseRow, arch: 'folo-n' as const, imgsz: 640, precision: 'f16' as const, source: 'measured' as const, samples: 3 };
    tpApi.throughput = async () => ({ ...table, training: [], inference: [{ ...f16, tensor_cores: false }, { ...f16, tensor_cores: true, latency_ms: 2.5 }] });
    const { target: tTp } = openRoute('/settings', () => <Throughput />, { api: tpApi });
    const rows = await until(() => { const r = qa('table[aria-label="Predictions, end to end"] .tp-row', tTp); return r.length ? r : null; }, 'prediction rows');
    const cells = (name: string) => { const i = qa('#throughput thead th', tTp).findIndex((th) => th.textContent?.trim() === name); return rows.map((r) => qa('td', r)[i]?.textContent?.trim()); };
    expect([cells('Precision'), cells('Latency')]).toEqual([['f16', 'f16 · tensor cores'], [expect.any(String), '2.50 ms']]);

    resetSubcase(); vi.useFakeTimers();
    const mockA = new MockApi('normal', 0), [sysA, tpA] = await Promise.all([mockA.system(), mockA.throughput()]);
    const routes: Record<string, unknown> = {
      '/api/health': HEALTH, '/api/system': sysA, '/api/system/throughput': tpA,
      '/api/cloud/providers': { providers: [] }, '/api/cloud/connections': { connections: [] }, '/api/cloud/instances': { instances: [] }, '/api/runs': { runs: [] },
    };
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.startsWith('http://127.0.0.1:17879'))
        return url.endsWith('/api/health') ? Response.json(HEALTH) : Response.json({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, { status: 401 });
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      const hit = Object.entries(routes).find(([k]) => url.endsWith(k));
      return Response.json(hit ? hit[1] : {});
    });
    prefs.serverUrl = 'http://127.0.0.1:17878';
    await hub.connect();
    const { target: tSw } = openRoute('/settings', () => <Settings />);
    await tickFake();
    expect([q('#system', tSw), q('#system .pool', tSw), q('#throughput', tSw)].every(Boolean)).toBe(true);
    typeIn(q<HTMLInputElement>('#server-url', tSw)!, 'http://127.0.0.1:17879');
    btn(tSw, /Save and reconnect/).click();
    await tickFake();
    expect([hub.mode, q('#connection .s-title', tSw)?.textContent?.includes('Not connected'), q('#system', tSw), q('#throughput', tSw), q('#cloud', tSw), q('#diagnostics', tSw)?.textContent?.includes('Not loaded')])
      .toEqual(['connecting', true, null, null, null, true]);
  });
});
