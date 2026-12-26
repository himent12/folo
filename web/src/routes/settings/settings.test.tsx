// @vitest-environment happy-dom
// Consolidated Settings page, unit & panel tests: page sections/jump/scroll-spy/Back scroll/GPU pool/server switch, pure helpers, ConnectionPanel, DiagnosticsPanel, Throughput, Appearance, and Cloud/ConnectDialog.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi, type Scenario } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import type { Capabilities, CloudField, CpuSimd, Gpu, TrainConfig } from '$lib/api/types';
import { parseThemeFile, THEME_FILE_MAX, type ParsedFile } from '$lib/design/themes';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { rank } from '$lib/shell/commandPalette/scoring';
import { installEntryMemory, restoringScroll } from '$lib/shell/entryMemory';
import { focusRoute } from '$lib/shell/routeFocus';
import { watched } from '$lib/shell/runList';
import { themeCommands } from '$lib/shell/themeCommands';
import { tabHistory } from '$lib/tabHistory.testing';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import { sectionAt } from '../firstStep';
import {
  btn, chooseOpt, click, deferred, findByText, flushMicro, HEALTH, mountRoot, mountView, nextFrame,
  onTeardown, openRoute, paletteItems, q, qa, resetSubcase, saveRouteState, setViewportWidth, setupHub,
  stubClipboard, stubDescriptor, stubDialogEnv, stubResizeObserver, submitForm, teardownRoute, textOf, tickFake, typeIn, until,
} from '../routeTestHarness.testing';
import Settings from '../Settings';
import Appearance, { importPicked, readPicked, resultText } from './Appearance';
import {
  capabilityRows, densityLabel, deviceSummary, formatDiagnosticsReport, formatPing, isSystemInfo,
  mergeFeatures, resolveDeviceLabel, safePingError, sanitizeServerUrl,
} from './capabilities';
import Cloud, { fieldMessage } from './Cloud';
import ConnectionPanel, { addressProblem, serverAddress } from './ConnectionPanel';
import DiagnosticsPanel from './DiagnosticsPanel';
import Throughput from './Throughput';

const initEnv = () => { stubDialogEnv(); hub.mode = 'mock'; hub.features = null; hub.serverMock = null; router.route = parse('#/settings'); };
const nextSub = () => { resetSubcase(); initEnv(); };
beforeEach(() => { saveRouteState(); initEnv(); });
afterEach(teardownRoute);

const openDlg = () => document.querySelector<HTMLDialogElement>('dialog[open]');
const openSettings = (opts: { path?: string; api?: Scenario | MockApi } = {}) => openRoute(opts.path ?? '/settings', () => <Settings />, { api: opts.api ?? 'normal' });
const resetThemes = () => { for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id); prefs.useTheme('light'); prefs.useTheme('dark'); prefs.theme = 'dark'; };
const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight' };
const themeJson = (over: Record<string, unknown> = {}) => JSON.stringify({ ...night, ...over });
const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(JSON.stringify(v)) });
const clickJump = (jump: HTMLElement, label: string, detail: number) => { qa('a', jump).find((a) => a.textContent === label)!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail })); flush(); };
const spySection = (root: HTMLElement, id: string) => { const scroll = vi.fn(); q<HTMLElement>(`#${id}`, root)!.scrollIntoView = scroll; const head = q<HTMLElement>(`#${id}-title`, root)!; expect(head).not.toBeNull(); return { head, scroll, focus: vi.spyOn(head, 'focus') }; };

describe('Settings page: sections, jump nav, Back scroll, GPU pool, and refused switch', () => {
  it('gates Cloud, retries System errors, validates URL/theme/remedies, handles jump nav/palette/landing focus, and Back scroll', async () => {
    const { target: tOff } = openSettings({ api: 'cloud-off' }), jOff = q<HTMLElement>('nav.jump', tOff)!;
    await until(() => jOff.textContent?.includes('System'), 'the System section');
    expect([qa('a', jOff).map((a) => a.textContent).includes('Cloud'), q('#cloud', tOff)]).toEqual([false, null]);

    const errApi = new MockApi('normal', 0), realSys = errApi.system.bind(errApi); let fail = true;
    vi.spyOn(errApi, 'system').mockImplementation(() => (fail ? Promise.reject(new ApiError(500, 'internal', 'boom', null, 'GET /api/system')) : realSys()));
    const { target: tErr } = openSettings({ api: errApi }), panel = await until(() => q('#system .err', tErr), 'the error');
    expect([q('.title', panel)?.textContent, qa('nav.jump a', tErr).map((a) => a.textContent).includes('System')]).toEqual(['Could not load the system information', true]);
    fail = false; btn(panel, /Retry/).click(); await until(() => q('#system', tErr) && !q('#system .err', tErr), 'the System section');

    prefs.theme = 'light';
    const { target } = openSettings(), input = q<HTMLInputElement>('#server-url', target)!;
    expect([input.getAttribute('aria-describedby'), q('label[for="server-url"]', target)?.textContent, undescribedFields(target)]).toEqual(['server-url-hint', 'Server URL', []]);
    typeIn(input, 'ftp://x'); const err = q('#server-url-error', target)!;
    expect([err.getAttribute('role'), err.textContent, input.getAttribute('aria-describedby'), input.getAttribute('aria-invalid')]).toEqual(['alert', 'The server URL must start with http:// or https://.', 'server-url-error', 'true']);

    const radios = () => qa<HTMLElement>('#appearance [role="radiogroup"][aria-label="Theme"] [role="radio"]', target);
    expect([radios().map((r) => r.textContent?.trim()), radios().map((r) => r.getAttribute('aria-checked')), q('#appearance .s-name', target)?.textContent, q('#appearance', target)?.textContent?.includes('Dark or light. The top bar and the command palette switch it too.')]).toEqual([['Dark', 'Light', 'System'], ['false', 'true', 'false'], 'Theme', true]);
    click(radios()[2]!); expect([prefs.theme, q('#appearance', target)?.textContent?.includes(`Follows your operating system, currently ${prefs.resolvedTheme}.`)]).toEqual(['system', true]);
    prefs.theme = 'dark'; flush(); expect([radios().map((r) => r.getAttribute('aria-checked')), q('input[name="theme"], .theme .preview', target)]).toEqual([['true', 'false', 'false'], null]);

    const { target: tFix } = openSettings({ api: 'no-tensor-cores' }), fixes = await until(() => { const f = qa('#system .cap-fix', tFix); return f.length ? f : null; }, 'the System panel');
    const tc = fixes.find((f) => f.textContent?.includes('--tensor-cores'))!, report = q<HTMLDetailsElement>('#system details.report', tFix)!, recs = qa('pre .rec', report);
    expect([q('pre.line', tc)!.textContent, Boolean(q('button[aria-label="Copy command"]', tc)), report.open, Boolean(q('.copy-at button[aria-label="Copy driver report"]', report)), q('pre button', report), recs.length > 1, q('pre', report)!.textContent]).toEqual(["$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores", true, false, true, null, true, recs.map((r) => r.textContent).join('\n')]);

    const { target: tNav } = openSettings(), jump = q<HTMLElement>('nav.jump', tNav)!;
    await until(() => jump.textContent?.includes('System'), 'the System section');
    expect(qa('a', jump).map((a) => a.textContent)).toEqual(['Connection', 'Cloud', 'Appearance', 'Units', 'Keyboard shortcuts', 'System', 'Throughput', 'Diagnostics', 'About']);
    const sys = spySection(tNav, 'system'); clickJump(jump, 'System', 1);
    expect([sys.scroll.mock.calls.at(-1), document.activeElement, sys.head.getAttribute('tabindex'), sys.focus.mock.calls.at(-1)]).toEqual([[{ block: 'start' }], sys.head, '-1', [{ preventScroll: true, focusVisible: false }]]);
    clickJump(jump, 'System', 0);
    expect([sys.focus.mock.calls.at(-1), q('a.on', jump)?.textContent, q('a.on', jump)?.getAttribute('aria-current'), location.hash, router.route.query.get('section')]).toEqual([[{ preventScroll: true }], 'System', 'location', '#/settings?section=system', 'system']);

    const go = vi.spyOn(router, 'go'), { target: t2 } = openSettings({ path: '/settings?section=cloud' }), entryBefore = router.entry, j2 = q<HTMLElement>('nav.jump', t2)!;
    await until(() => j2.textContent?.includes('Cloud'), 'the Cloud section'); const about = spySection(t2, 'about'); clickJump(j2, 'About', 1); await nextFrame();
    expect([location.hash, router.route.query.get('section'), router.entry, go.mock.calls.length, go.mock.calls[0], document.activeElement, about.scroll.mock.calls, about.focus.mock.calls.at(-1)]).toEqual(['#/settings?section=about', 'about', entryBefore, 1, ['/settings?section=about', { replace: true }], about.head, [[{ block: 'start' }]], [{ preventScroll: true, focusVisible: false }]]);
    window.dispatchEvent(new Event('wheel')); window.dispatchEvent(new Event('scroll')); await nextFrame(); expect([go.mock.calls.length, location.hash]).toEqual([1, '#/settings?section=about']);

    const units = spySection(t2, 'units'); clickJump(j2, 'Units', 0); await nextFrame();
    expect([location.hash, units.focus.mock.calls.length, document.activeElement, units.focus.mock.calls.at(-1)]).toEqual(['#/settings?section=units', 1, units.head, [{ preventScroll: true }]]);
    window.dispatchEvent(new Event('wheel')); units.head.blur(); paletteItems({ cloud: true }).find((item) => item.id === 'settings-units')!.run(); await nextFrame();
    expect([units.scroll.mock.calls.length, document.activeElement]).toEqual([2, units.head]);

    const unhold = router.holdWhile((to) => to.name !== 'settings'); onTeardown(unhold); router.go('/runs');
    expect([router.route.name, router.location.name, location.hash]).toEqual(['settings', 'runs', '#/runs']);
    go.mockClear(); clickJump(j2, 'About', 1); expect([go.mock.calls.length, router.location.name, location.hash]).toEqual([0, 'runs', '#/runs']); unhold(); go.mockRestore();

    const { target: t3 } = openSettings({ path: '/settings?section=system' }), j3 = q<HTMLElement>('nav.jump', t3)!;
    await until(() => q('a.on', j3)?.textContent === 'System', 'System chosen by URL'); expect(q('a.on', j3)?.getAttribute('href')).toBe('#/settings?section=system');
    window.dispatchEvent(new Event('scroll')); await nextFrame(); expect(q('a.on', j3)?.textContent).toBe('System');
    window.dispatchEvent(new Event('wheel')); await until(() => q('a.on', j3)?.textContent !== 'System', 'scroll-spy again');

    const jumps: string[] = []; stubDescriptor(HTMLElement.prototype, 'scrollIntoView', { value(this: HTMLElement) { jumps.push(this.id); }, writable: true });
    const protoFocus = vi.spyOn(HTMLElement.prototype, 'focus'), { target: tRe } = openSettings({ path: '/settings?section=system' });
    await until(() => jumps.length === 1, 'the first jump'); const reHead = q<HTMLElement>('#system-title', tRe)!;
    expect([reHead !== null, jumps, document.activeElement === reHead, protoFocus.mock.contexts.at(-1) === reHead, protoFocus.mock.calls.at(-1)]).toEqual([true, ['system'], true, true, [{ preventScroll: true, focusVisible: false }]]);
    reHead.blur(); router.route = parse('#/settings'); flush(); await nextFrame(); expect(jumps).toHaveLength(1);
    router.route = parse('#/settings?section=system'); await until(() => jumps.length === 2, 'the second jump'); expect([jumps, document.activeElement === reHead]).toEqual([['system', 'system'], true]);

    const top = vi.spyOn(window, 'scrollTo').mockImplementation(() => {}), { target: tLand } = openSettings({ path: '/settings?section=units' }), uHead = q<HTMLElement>('#units-title', tLand)!;
    expect([uHead !== null, uHead.hasAttribute('data-route-landing'), focusRoute(tLand) === uHead, document.activeElement === uHead, top.mock.calls.length]).toEqual([true, true, true, true, 0]);
  });

  it('gives Back scroll precedence over ?section=, formats GPU pool/units/f16 throughput, and clears panels on refused switch (R17)', async () => {
    vi.useFakeTimers(); sessionStorage.clear();
    const tab = tabHistory(); router.go('/runs', { replace: true }); let y = 0;
    const scroll = (to: number) => ((y = to), window.dispatchEvent(new Event('scroll')));
    vi.spyOn(window, 'scrollY', 'get').mockImplementation(() => y);
    vi.spyOn(window, 'scrollTo').mockImplementation(((_x: number, to: number) => void scroll(to)) as unknown as typeof window.scrollTo);
    vi.spyOn(document.documentElement, 'scrollHeight', 'get').mockImplementation(() => 5000);
    const jumps: string[] = []; stubDescriptor(HTMLElement.prototype, 'scrollIntoView', { value(this: HTMLElement) { jumps.push(this.id); scroll(800); }, writable: true });
    const ro = stubResizeObserver(); onTeardown(installEntryMemory());
    router.go('/settings?section=units'); const first = openRoute('/settings?section=units', () => <Settings />, { api: 'normal', syncHistory: false });
    await tickFake(50); expect(jumps).toEqual(['units']); ro.trigger(); expect(jumps).toEqual(['units', 'units']);
    window.dispatchEvent(new Event('wheel')); scroll(2000); router.go('/runs'); first.unmount();
    tab.back(); await tickFake(1); expect(router.route.query.get('section')).toBe('units');
    openRoute('/settings?section=units', () => <Settings />, { syncHistory: false }); await tickFake(1000); expect([restoringScroll(), y]).toEqual([false, 2000]);
    ro.trigger(); await tickFake(50); expect([jumps, y]).toEqual([['units', 'units'], 2000]);
    router.go('/settings');

    nextSub(); prefs.units = 'binary';
    const { target } = openSettings(), row = await until(() => qa('#system .s-row', target).find((r) => q('.s-name', r)?.textContent === "FOLO's GPU memory"), 'GPU memory row');
    expect(qa('.pool .ui-meta > span', row).map((x) => x.textContent)).toEqual(['4.6 GiB in use', '901.1 MiB cached', 'peak 5.3 GiB']);
    const picked = () => q('#units [aria-checked="true"], #units [aria-pressed="true"]', target)?.textContent; expect(picked()).toMatch(/^Binary/);
    localStorage.setItem('folo.prefs', JSON.stringify({ ...JSON.parse(localStorage.getItem('folo.prefs')!), units: 'metric' }));
    window.dispatchEvent(new StorageEvent('storage', { key: 'folo.prefs' })); flush(); expect([picked()?.startsWith('Metric'), q('#system .pool', target)?.textContent?.includes('GB')]).toEqual([true, true]);
    const { target: tEmp } = openSettings({ api: 'empty' }); await until(() => q('#system', tEmp), 'the System panel'); expect(tEmp.textContent).not.toContain("FOLO's GPU memory");

    const tpApi = new MockApi('normal', 0), table = await tpApi.throughput(), baseRow = table.inference.find((r) => r.device === table.device && r.precision === 'f32')!;
    const f16 = { ...baseRow, arch: 'folo-n' as const, imgsz: 640, precision: 'f16' as const, source: 'measured' as const, samples: 3 };
    tpApi.throughput = async () => ({ ...table, training: [], inference: [{ ...f16, tensor_cores: false }, { ...f16, tensor_cores: true, latency_ms: 2.5 }] });
    const { target: tTp } = openRoute('/settings', () => <Throughput />, { api: tpApi }), rows = await until(() => { const r = qa('table[aria-label="Predictions, end to end"] .tp-row', tTp); return r.length ? r : null; }, 'prediction rows');
    const cells = (name: string) => { const i = qa('#throughput thead th', tTp).findIndex((th) => th.textContent?.trim() === name); return rows.map((r) => qa('td', r)[i]?.textContent?.trim()); };
    expect([cells('Precision'), cells('Latency')]).toEqual([['f16', 'f16 · tensor cores'], [expect.any(String), '2.50 ms']]);

    nextSub(); vi.useFakeTimers();
    const mockA = new MockApi('normal', 0), [sysA, tpA] = await Promise.all([mockA.system(), mockA.throughput()]);
    const routes: Record<string, unknown> = { '/api/health': HEALTH, '/api/system': sysA, '/api/system/throughput': tpA, '/api/cloud/providers': { providers: [] }, '/api/cloud/connections': { connections: [] }, '/api/cloud/instances': { instances: [] }, '/api/runs': { runs: [] } };
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.startsWith('http://127.0.0.1:17879')) return url.endsWith('/api/health') ? Response.json(HEALTH) : Response.json({ error: { code: 'unauthorized', message: 'this server needs a token', hint: null } }, { status: 401 });
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      const hit = Object.entries(routes).find(([k]) => url.endsWith(k)); return Response.json(hit ? hit[1] : {});
    });
    prefs.serverUrl = 'http://127.0.0.1:17878'; await hub.connect();
    const { target: tSw } = openRoute('/settings', () => <Settings />); await tickFake();
    expect([q('#system', tSw), q('#system .pool', tSw), q('#throughput', tSw)].every(Boolean)).toBe(true);
    typeIn(q<HTMLInputElement>('#server-url', tSw)!, 'http://127.0.0.1:17879'); btn(tSw, /Save and reconnect/).click(); await tickFake();
    expect([hub.mode, q('#connection .s-title', tSw)?.textContent?.includes('Not connected'), q('#system', tSw), q('#throughput', tSw), q('#cloud', tSw), q('#diagnostics', tSw)?.textContent?.includes('Not loaded')]).toEqual(['connecting', true, null, null, null, true]);
  });
});

describe('Settings pure helpers: scroll-spy, capabilities, diagnostics, URLs & theme streaming', () => {
  const gpu: Gpu = { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 0, util: null };
  const on: Capabilities = { device: 'gpu:0', shader_f16: true, tensor_cores: { available: true, enabled: true, reason: null }, amp: { available: true, reason: null } };
  const offReason = 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)';
  const simd = (over: Partial<CpuSimd> = {}): CpuSimd => ({ avx2: false, avx_vnni: false, avx512_vnni: false, neon: false, int8_fast: false, int8_kernel: 'portable', ...over });

  it('tracks scroll-spy, capabilityRows/SIMD, URL/report sanitization, addressProblem, fieldMessage, and theme file streaming', async () => {
    const page = (scroll: number) => [{ id: 'connection', top: 120 }, { id: 'appearance', top: 600 }, { id: 'system', top: 2400 }, { id: 'about', top: 4000 }].map((s) => ({ ...s, top: s.top - scroll }));
    expect([sectionAt(page(0), 120), sectionAt(page(500), 120), sectionAt(page(2400), 120), sectionAt([], 120)]).toEqual(['connection', 'appearance', 'system', undefined]);

    const allOn = capabilityRows(on);
    expect([allOn.map((r) => [r.id, r.state, r.word]), allOn.every((r) => r.raw === null && r.fix === null)]).toEqual([[['f16', 'on', 'Available'], ['tensor_cores', 'on', 'On'], ['amp', 'on', 'Available']], true]);
    const [, tc, amp] = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: offReason }, amp: { available: false, reason: `mixed-precision training (amp) needs ...: gpu:0 has tensor cores ${offReason}` } });
    expect(tc).toMatchObject({ state: 'off', word: 'Off', raw: offReason, fix: { say: 'Restart the server with them on:', command: 'folo serve --tensor-cores' } });
    expect([amp!.state, amp!.word, amp!.fix, amp!.note.includes('See the command under Tensor cores.'), amp!.raw?.includes('mixed-precision')]).toEqual(['none', 'Not available', null, true, true]);
    const none = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: RTX (Dx12) has no cooperative matrices in wgpu' }, amp: { available: false, reason: 'x' } });
    expect(none[1]).toMatchObject({ state: 'none', word: 'Not available', fix: { say: 'Restart the server on Vulkan to use them.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores" } });
    expect([none[2]!.note.includes('See the command under Tensor cores.'), none[2]!.fix]).toEqual([true, null]);
    const metal = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: no cooperative matrices' }, amp: { available: false, reason: 'x' } }, [{ ...gpu, backend: 'metal' }]);
    expect([metal[1]!.fix, metal[2]!.fix, metal[2]!.note.includes('See the command'), capabilityRows({ ...on, shader_f16: false }, [{ ...gpu, backend: 'dx12' }])[0]!.fix, capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: 'off: something new' } })[1]!.note]).toEqual([null, null, false, { say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve" }, 'Off: something new.']);
    const cpuRows = capabilityRows({ device: 'cpu', shader_f16: false, tensor_cores: { available: false, enabled: false, reason: 'off: no GPU' }, amp: { available: false, reason: 'needs a GPU' } });
    expect([cpuRows[0]!.state, cpuRows[0]!.fix, /CPU/.test(cpuRows[1]!.note), /trains on the CPU/.test(cpuRows[2]!.note), deviceSummary(on, [gpu], 'Ryzen'), deviceSummary({ device: 'cpu' }, [gpu], 'AMD Ryzen 9'), deviceSummary({ device: 'gpu:3' }, [gpu], '')]).toEqual(['none', null, true, true, 'NVIDIA GeForce RTX 4080 SUPER · Vulkan', 'AMD Ryzen 9', 'gpu:3']);
    const reason = 'off: the tensor-core self-test failed (results differ from the standard kernels)', st = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason }, amp: { available: false, reason: `mixed-precision training (amp) needs a GPU with tensor cores: gpu:0 has tensor cores ${reason}` } });
    expect([st[1]!.fix, st[2]!.fix, st[2]!.note.includes('self-test failed'), st[2]!.note.includes('See the command under Tensor cores.')]).toEqual([{ say: 'To see why, run:', command: 'folo doctor --tensor-cores' }, null, true, true]);
    for (const [over, state, word, noteSub, forbidSimd] of [
      [{ avx2: true, avx_vnni: true, avx512_vnni: true, int8_fast: true, int8_kernel: 'AVX-512 VNNI (512-bit)' }, 'on', 'AVX-512 VNNI (512-bit)', 'AVX-512 VNNI, AVX-VNNI, AVX2', false],
      [{ avx2: true, int8_kernel: 'AVX2' }, 'on', 'AVX2', 'without hardware VNNI (AVX2)', false], [{}, 'none', 'portable', 'portable scalar kernel', false],
      [{ avx2: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: AVX2)', true], [{ neon: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: NEON)', true],
    ] as [Partial<CpuSimd>, 'on' | 'none', string, string, boolean][]) { const row = capabilityRows(on, [gpu], simd(over))[3]!; expect([row.id, row.label, row.state, row.word, row.note.includes(noteSub), forbidSimd && /SIMD accelerates/i.test(row.note)]).toEqual(['cpu_simd', 'CPU int8 SIMD', state, word, true, false]); }

    expect([sanitizeServerUrl('https://alice:supersecret@folo.example.com:8443/users/alice:pw@other/?token=xyz#frag'), sanitizeServerUrl('127.0.0.1:7878/'), sanitizeServerUrl('[::1]:7878/api'), sanitizeServerUrl('', 'http://localhost:5173/?secret=1'), sanitizeServerUrl('', 'null'), sanitizeServerUrl('', '')]).toEqual(['https://folo.example.com:8443', 'http://127.0.0.1:7878', 'http://[::1]:7878', 'http://localhost:5173', 'same-origin', 'same-origin']);
    for (const bad of ['C:\\Users\\alice\\private-folo', 'C:/Users/alice/private-folo', './private-folo', '../private-folo', 'private-folo/data', ' https://example.com ', 'file:/home/alice/private-folo', '/etc/passwd', '\\\\server\\share\\secret', 'https://user\\@secret.com', 'http://bad host:7878', 'ftp://secret:pass@host/path', 'javascript:alert(1)']) expect(sanitizeServerUrl(bad), bad).toBe('(invalid URL)');
    expect([
      isSystemInfo({ status: 'ok' }), isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } }), isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: 'yes' } }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: true, avx_vnni: true, avx512_vnni: false, neon: false, int8_fast: true, int8_kernel: 'AVX-VNNI' } }), isSystemInfo(null), resolveDeviceLabel({ status: 'ok' } as never),
      safePingError(new ApiError(0, 'network', 'Failed to fetch', null, 'GET /api/system')), safePingError(new ApiError(503, 'unavailable', 'secret path C:/Users/alice/data https://u:p@h/?t=1', null, 'GET /api/system')),
      safePingError(new DOMException('timeout', 'TimeoutError')), safePingError(new Error('Invalid /api/system response')), safePingError(new Error('raw internal stack')),
      formatPing(null), formatPing(0.3), formatPing(14.6), formatPing(null, 'HTTP 503'), densityLabel('s'), densityLabel('m'), densityLabel('l'), mergeFeatures(['throughput', 'cloud', 'https://u:p@host/?t=1'], ['cloud', 'benchmark', '  ']),
    ]).toEqual([false, false, false, true, false, { id: '—', summary: 'Not loaded' }, 'Unreachable', 'HTTP 503', 'Timed out', 'Invalid response', 'Unreachable', 'Not measured', '<1 ms', '15 ms', 'Failed (HTTP 503)', 'Compact (S)', 'Medium (M)', 'Large (L)', ['benchmark', 'cloud', 'throughput']]);

    const report = formatDiagnosticsReport({ studioVersion: '0.1.0', serverVersion: '0.4.2', mode: 'live', offline: false, serverMock: false, serverUrl: 'https://user:topsecret@gpu.internal:7878/users/alice:pw@h/?api_key=leak', origin: 'http://localhost:5173', deviceId: 'gpu:0', deviceSummary: 'RTX 4080 SUPER · Vulkan /home/alice/private-folo token=example-secret', cpuSimd: { kernel: 'AVX-512 VNNI (512-bit)', extensions: ['AVX-512 VNNI', 'AVX-VNNI', 'AVX2'] }, features: ['cloud', 'throughput', 'bad feature/secret'], pingMs: null, pingErrorSafe: 'HTTP 503', themeMode: 'system', resolvedTheme: 'dark', themeName: 'Midnight', themeId: 'midnight', units: 'binary', gridDensity: 's', gridBoxes: false, viewport: '1440×900' });
    for (const line of ['FOLO Studio Diagnostics', '- Studio: 0.1.0', '- Server: folo serve 0.4.2 (live)', '- Endpoint: https://gpu.internal:7878', '- Ping (/api/system): Failed (HTTP 503)', '- Device: RTX 4080 SUPER · Vulkan [redacted] [redacted] (gpu:0)', '- CPU int8 SIMD: AVX-512 VNNI (512-bit) (AVX-512 VNNI, AVX-VNNI, AVX2)', '- Features: cloud, throughput', '- Theme: Midnight (midnight, system → dark)', '- Units: binary', '- Grid: Compact (S), boxes off', '- Viewport: 1440×900']) expect(report).toContain(line);
    for (const leaked of ['topsecret', 'alice:pw', 'private-folo', 'example-secret', 'api_key', 'bad feature']) expect(report).not.toContain(leaked);

    expect([serverAddress(' localhost:7915/ '), serverAddress('127.0.0.1:7915'), serverAddress('https://folo.example.com'), serverAddress(''), addressProblem(serverAddress('ftp://x')), addressProblem(serverAddress('ftp://')), fieldMessage({ key: 'url', label: 'Server URL' } as CloudField, '`url` must start with https:// or http://'), fieldMessage({ key: 'worker_base_url', label: 'Worker download URL' } as CloudField, '`worker_base_url` has no host')]).toEqual(['http://localhost:7915', 'http://127.0.0.1:7915', 'https://folo.example.com', '', 'The server URL must start with http:// or https://.', 'The server URL must start with http:// or https://.', 'The server URL must start with https:// or http://.', 'The worker download URL has no host.']);
    for (const ok of ['localhost:7915', '', '[::1]:7878', 'https://folo.example.com/studio', 'https://folo.example.com/@team']) expect(addressProblem(serverAddress(ok)), ok).toBeNull();
    for (const bad of ['http://a b', 'http://:7878', 'http://', 'http:///studio', '/studio', 'https:/localhost:7878', 'http://localhost:', 'http://[::1]:', 'http://127.0.0.1:7878\\', 'http://127.0.0.1:7878\\api', 'http://@localhost', 'http://:@localhost', 'http://localhost:99999', 'http://localhost:abc', 'http://localhost:0', 'http://[::1', 'http://127.0.0.1:7878?foo=1', 'http://127.0.0.1:7878?', 'http://127.0.0.1:7878#section', 'http://user:pass@127.0.0.1:7878', 'javascript:alert(1)']) expect(addressProblem(serverAddress(bad)), bad).toBe('Use a full address like http://127.0.0.1:7878.');

    const log: string[] = [];
    const file = (name: string, size: number, body: string, gate?: Promise<void>) => ({ name, size, arrayBuffer: async () => { if (size > THEME_FILE_MAX) throw new Error('a refused file was read'); log.push(`read ${name}`); await gate; return new TextEncoder().encode(body).buffer; } }) as unknown as File;
    const pick = [file('a.json', 10, themeJson()), file('huge.json', THEME_FILE_MAX + 1, ''), file('b.json', 10, '{')], files = readPicked(pick);
    expect((await files.next()).value).toMatchObject({ file: 'a.json', ok: true, theme: { id: 'night' } }); expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toEqual({ file: 'huge.json', ok: false, error: '(file): larger than 1 MB; not a theme' }); expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toMatchObject({ file: 'b.json', ok: false }); expect([log, (await files.next()).done]).toEqual([['read a.json', 'read b.json'], true]);
    expect((await importPicked(pick)).map(resultText)).toEqual(['Installed Night (a.json)', 'huge.json: larger than 1 MB; not a theme', expect.stringMatching(/^b\.json: not valid JSON/)]);
    expect((await importPicked([file('edge.json', THEME_FILE_MAX, themeJson().padEnd(THEME_FILE_MAX, ' '))]))[0]).toMatchObject({ ok: true, replaced: true });

    resetThemes(); log.length = 0; const gate = deferred();
    const one = importPicked([file('first.json', 10, themeJson({ name: 'First' }), gate.promise)]), two = importPicked([file('second.json', 10, themeJson({ name: 'Second' }))]);
    await new Promise((r) => setTimeout(r, 10)); expect([log, prefs.customThemes.length]).toEqual([['read first.json'], 0]);
    gate.resolve(); expect([(await one).map(resultText), (await two).map(resultText), prefs.customThemes.map((t) => t.name)]).toEqual([['Installed First (first.json)'], ['Replaced Second (second.json)'], ['Second']]);

    resetThemes(); const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(400_000)}${']'.repeat(400_000)}}`;
    const gone = { name: 'gone.json', get size(): number { throw new Error('gone'); }, arrayBuffer: () => Promise.reject(new Error('never read')) } as unknown as File;
    const res = await importPicked([file('a.json', 10, themeJson()), file('deep.json', deep.length, deep), gone, file('b.json', 10, themeJson({ id: 'dusk', name: 'Dusk' }))]);
    expect([res.map(resultText), prefs.customThemes.map((t) => t.id)]).toEqual([['Installed Night (a.json)', 'deep.json: not valid JSON (nested too deep)', "gone.json: couldn't read (gone)", 'Installed Dusk (b.json)'], ['night', 'dusk']]);

    resetThemes(); prefs.installThemes([parsed('n.json', night)]); const items = themeCommands();
    expect([items.map((i) => i.label), items.every((i) => i.scoped), rank(items, ''), rank(items, 'paper')[0]?.label, rank(items, 'theme').length, items[0]!.hint]).toEqual([['Theme: Dark', 'Theme: Midnight', 'Theme: Dim', 'Theme: High contrast dark', 'Theme: Night', 'Theme: Light', 'Theme: Paper', 'Theme: High contrast light'], true, [], 'Theme: Paper', items.length, ['Dark', 'in use']]);
    items.find((i) => i.label === 'Theme: Paper')!.run(); expect([prefs.theme, prefs.lightTheme]).toEqual(['light', 'paper']);
    themeCommands().find((i) => i.label === 'Theme: Night')!.run(); expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.base]).toEqual(['dark', 'night', 'midnight']);
  });
});

describe('Settings panels: ConnectionPanel, DiagnosticsPanel, Throughput, and Appearance', () => {
  it('verifies ConnectionPanel probes/aborts/demo buttons and DiagnosticsPanel ping/refresh/abort/copy', async () => {
    const testAndExpect = async (root: HTMLElement, expected: string) => { btn(root, /Test/).click(); return (await until(() => { const t = q('.test', root); return t?.textContent?.includes(expected) ? t : null; }, expected)).classList.contains('ok'); };
    const stubLoc = (href: string, search: string) => { const assign = vi.fn(); vi.stubGlobal('location', { ...location, href, search, origin: 'http://127.0.0.1:7878', assign }); return assign; };

    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const { target: t1 } = mountView(() => <ConnectionPanel />), inp1 = q<HTMLInputElement>('#server-url', t1)!;
    typeIn(inp1, 'http://127.0.0.1:1'); await testAndExpect(t1, 'Cannot reach the FOLO server');
    typeIn(inp1, 'localhost:7915'); expect([q('.test', t1), q('.msg.error', t1)]).toEqual([null, null]);

    nextSub(); const signals: AbortSignal[] = [];
    vi.stubGlobal('fetch', (_u: string, init?: RequestInit) => { if (init?.signal) signals.push(init.signal); return new Promise<Response>((_, no) => init?.signal?.addEventListener('abort', () => no(new DOMException('aborted', 'AbortError')), { once: true })); });
    const { target: t2 } = mountView(() => <ConnectionPanel />), inp2 = q<HTMLInputElement>('#server-url', t2)!; typeIn(inp2, 'http://127.0.0.1:7878');
    inp2.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); flush(); expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    inp2.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); flush(); expect([signals.length, signals[0]!.aborted, signals[1]!.aborted]).toEqual([2, true, false]);
    typeIn(inp2, 'http://127.0.0.1:7879'); expect(signals[1]!.aborted).toBe(true);

    nextSub(); const connects: (() => void)[] = []; vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => connects.push(r)));
    const { target: t3 } = mountView(() => <ConnectionPanel />), inp3 = q<HTMLInputElement>('#server-url', t3)!, saveBtn = () => qa<HTMLButtonElement>('.row-actions button', t3).at(-1)!;
    typeIn(inp3, 'http://127.0.0.1:7871'); click(saveBtn()); typeIn(inp3, 'http://127.0.0.1:7872'); click(saveBtn()); expect(connects).toHaveLength(2);
    hub.mode = 'connecting'; connects[0]!(); await flushMicro(2); expect(toast.items).toEqual([]);
    hub.mode = 'live'; hub.version = '0.1.0'; connects[1]!(); await until(() => toast.items.length === 1, 'toast'); expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Connected' });

    nextSub(); let answer = Response.json({ service: 'other' }); vi.stubGlobal('fetch', async () => answer); const { target: t4 } = mountView(() => <ConnectionPanel />);
    for (const [resp, msg] of [[Response.json({ service: 'other' }), 'This address answered, but not as a FOLO server.'], [new Response('', { status: 401 }), 'This server asks for sign-in (401).'], [Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false }), 'Reachable: folo serve 0.1.0']] as const) { answer = resp; await testAndExpect(t4, msg); }

    nextSub(); let head: number | 'reset' = 401;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { if (!(url.endsWith('/api/runs') && init?.method === 'HEAD')) return Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false }); if (head === 'reset') throw new TypeError('Failed to fetch'); return new Response(null, { status: head }); });
    const { target: t5 } = mountView(() => <ConnectionPanel />);
    for (const [h, msg, ok] of [[401, "This server needs a token (folo serve --token), which Studio can't send.", false], [403, 'This server refuses access (403).', false], ['reset', 'Reachable: folo serve 0.1.0, but access could not be confirmed.', false], [404, 'but access could not be confirmed.', false], [200, 'Reachable: folo serve 0.1.0', true]] as const) { head = h; expect(await testAndExpect(t5, msg)).toBe(ok); }

    nextSub(); vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const assign = stubLoc('http://127.0.0.1:7878/#/settings', ''), { target: t6 } = mountView(() => <ConnectionPanel />);
    expect(findByText(t6, /Use demo data/)).toBeUndefined(); await hub.connect(); flush();
    expect([hub.mode, q('.s-title', t6)?.textContent]).toEqual(['connecting', 'Server offline']);
    btn(t6, /Use demo data/).click(); expect(assign).toHaveBeenCalledWith('http://127.0.0.1:7878/?mock=1#/settings');

    const leaveBtn = (r: HTMLElement) => qa<HTMLButtonElement>('.row-actions button', r).find((b) => b.textContent?.includes('Leave demo data'));
    nextSub(); const assign2 = stubLoc('http://127.0.0.1:7878/?mock=1&scenario=error&keep=1#/settings', '?mock=1&scenario=error&keep=1'); hub.mode = 'mock';
    const { target: t7 } = mountView(() => <ConnectionPanel />); expect(leaveBtn(t7)).toBeDefined(); leaveBtn(t7)!.click(); expect(assign2).toHaveBeenCalledWith('http://127.0.0.1:7878/?keep=1#/settings');
    hub.mode = 'live'; flush(); expect(leaveBtn(t7)).toBeUndefined();
    nextSub(); const assign3 = stubLoc('http://127.0.0.1:7878/?mock=1#/settings', '?mock=1'); hub.mode = 'mock'; leaveBtn(mountView(() => <ConnectionPanel />).target)!.click(); expect(assign3).toHaveBeenCalledWith('http://127.0.0.1:7878/#/settings');
    nextSub(); stubLoc('http://127.0.0.1:7878/#/settings', ''); hub.mode = 'mock'; expect(leaveBtn(mountView(() => <ConnectionPanel />).target)).toBeUndefined();
  });

  it('verifies DiagnosticsPanel ping/refresh/abort/copy', async () => {
    hub.version = '0.4.2'; const dApi1 = new MockApi('normal', 0), base = await dApi1.system(); let call = 0, clock = 100;
    vi.spyOn(performance, 'now').mockImplementation(() => clock);
    vi.spyOn(dApi1, 'system').mockImplementation(async () => (++call === 1 ? ((clock += 18), base) : ((clock += 7), { ...base, features: [...(base.features ?? []), 'custom_diag_flag'] })));
    setupHub(dApi1); router.route = parse('#/settings?section=diagnostics'); const { target: td1 } = mountView(() => <Settings />, { flush: false });
    const p1 = await until(() => { const p = q<HTMLElement>('#diagnostics', td1); return p?.textContent?.includes('18 ms') ? p : null; }, 'initial ping');
    for (const s of ['Built-in demo 0.4.2 (mock)', 'Medium (M)', 'CPU int8 SIMD', 'AVX-VNNI']) expect(p1.textContent).toContain(s);
    expect(q('nav.jump a.on', td1)?.getAttribute('href')).toBe('#/settings?section=diagnostics');
    btn(p1, 'Ping').click(); await until(() => p1.textContent?.includes('7 ms'), 'manual ping');
    expect([p1.textContent?.includes('custom_diag_flag'), p1.querySelector('[role="status"]')?.textContent?.includes('7 ms')]).toEqual([true, true]);

    nextSub(); const dApi2 = new MockApi('normal', 0), base2 = await dApi2.system(); let fail = false;
    vi.spyOn(dApi2, 'system').mockImplementation(async () => { if (fail) throw new ApiError(503, 'unavailable', 'Secret /home/alice/path down', null, 'GET /api/system'); return base2; });
    setupHub(dApi2); const { target: td2 } = mountView(() => <Settings />, { flush: false }), p2 = await until(() => { const p = q<HTMLElement>('#diagnostics', td2); return p?.textContent?.includes('gpu:0') ? p : null; }, 'device');
    fail = true; const pingBtn = btn(p2, 'Ping'); pingBtn.click(); await until(() => q('.diag-err', p2), 'error');
    expect([p2.textContent?.includes('gpu:0'), q('[role="status"]', p2)?.textContent]).toEqual([true, 'Server ping failed: HTTP 503']);
    vi.spyOn(dApi2, 'system').mockResolvedValueOnce({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } } as never); pingBtn.click();
    await until(() => q('.diag-err', p2)?.textContent?.includes('Invalid /api/system response'), 'invalid');
    const live = q('[role="status"]', p2)!, seen: string[] = []; const obs = new MutationObserver(() => seen.push(live.textContent ?? '')); obs.observe(live, { characterData: true, childList: true, subtree: true }); onTeardown(() => obs.disconnect());
    vi.spyOn(dApi2, 'system').mockResolvedValueOnce({ status: 'ok' } as never); pingBtn.click(); await until(() => seen.includes('Server ping failed: Invalid response'), 'repeated live mutation');

    nextSub(); const dApi3 = new MockApi('normal', 0), base3 = await dApi3.system(); let mode: 'fail' | 'ok' = 'fail';
    vi.spyOn(dApi3, 'system').mockImplementation(async () => (mode === 'fail' ? Promise.reject(new ApiError(503, 'unavailable', 'Temporary outage', null, 'GET /api/system')) : { ...base3, features: ['manual_ping_feature'] }));
    setupHub(dApi3); const { target: td3 } = mountView(() => <Settings />, { flush: false }); await until(() => q('#system .err', td3), 'initial System error');
    mode = 'ok'; const p3 = q<HTMLElement>('#diagnostics', td3)!; btn(p3, 'Ping').click(); await until(() => p3.textContent?.includes('manual_ping_feature'), 'manual ping feature');
    mode = 'fail'; btn(q('#system', td3)!, /Retry/).click(); await until(() => q('.diag-err', p3), 'retry error');
    expect([p3.textContent?.includes('manual_ping_feature'), p3.textContent?.includes('gpu:0')]).toEqual([true, true]);

    nextSub(); const apiA = new MockApi('normal', 0), sysA = await apiA.system(), gate = deferred<typeof sysA>(); let capturedSignal: AbortSignal | undefined;
    apiA.system = ((sig?: AbortSignal) => ((capturedSignal = sig), gate.promise)) as typeof apiA.system; setupHub(apiA);
    const pd1 = q<HTMLElement>('#diagnostics', mountView(() => <DiagnosticsPanel initialPingMs={null} initialPingSeq={0} studioVersion="0.1.0" />).target)!, pBtn = btn(pd1, 'Ping');
    click(pBtn); expect(capturedSignal?.aborted).toBe(false); hub.mode = 'connecting'; flush(); expect([capturedSignal?.aborted, pBtn.disabled]).toEqual([true, true]);
    gate.resolve({ ...sysA, features: ['server_a_only'] }); await flushMicro(2); expect([pd1.textContent?.includes('server_a_only'), q('[role="status"]', pd1)?.textContent]).toEqual([false, '']);

    nextSub(); vi.useFakeTimers(); const apiB = new MockApi('normal', 0), sysB = await apiB.system();
    setupHub(apiB); prefs.serverUrl = 'http://admin:pw@127.0.0.1:7878/users/alice:pw@h/?token=secret'; const writeText = stubClipboard();
    const pd2 = q<HTMLElement>('#diagnostics', mountView(() => <DiagnosticsPanel system={sysB} systemError={new ApiError(503, 'unavailable', 'leak /home/alice/secret https://u:p@h/?t=1', null, 'GET /api/system')} initialPingMs={null} initialPingSeq={1} studioVersion="0.1.0" />).target)!;
    const copyBtn = () => qa<HTMLButtonElement>('button', pd2).find((b) => /Copy diagnostics|Copied/.test(textOf(b)))!;
    copyBtn().click(); await until(() => textOf(copyBtn()) === 'Copied', 'Copied'); expect(writeText).toHaveBeenCalledTimes(1);
    const copied = writeText.mock.calls[0]![0] as string;
    for (const s of ['FOLO Studio Diagnostics', '- Endpoint: http://127.0.0.1:7878', '- Ping (/api/system): Failed (HTTP 503)']) expect(copied).toContain(s);
    for (const s of ['pw', 'secret', '/home/alice']) expect(copied).not.toContain(s);
    expect(q('[role="status"]', pd2)?.textContent).toBe('Diagnostics copied to clipboard'); vi.advanceTimersByTime(2100); flush(); expect(textOf(copyBtn())).toBe('Copy diagnostics');
    const toastErr = vi.spyOn(toast, 'error').mockImplementation(() => 0), errObj = new Error('Permission denied');
    writeText.mockRejectedValueOnce(errObj); copyBtn().click(); await until(() => toastErr.mock.calls.length, 'toast');
    expect([toastErr.mock.calls[0], textOf(copyBtn()), q('[role="status"]', pd2)?.textContent]).toEqual([[errObj, 'Could not copy diagnostics'], 'Copy diagnostics', 'Could not copy diagnostics']);
    toastErr.mockClear(); stubDescriptor(navigator, 'clipboard', { value: undefined, writable: true }); copyBtn().click();
    await until(() => toastErr.mock.calls.length, 'missing clipboard toast'); expect(toastErr.mock.calls[0]![1]).toBe('Could not copy diagnostics');
  });

  it('keeps a keyboard retry focused and busy through a slow first load and a second failure', async () => {
    const api = setupHub();
    const pending = deferred<never>(), failure = new Error('offline');
    const reads = vi.spyOn(api, 'throughput').mockRejectedValueOnce(failure).mockReturnValueOnce(pending.promise);
    const { target } = mountView(() => <Throughput />);
    const retry = await until(() => findByText(target, 'Reload measurements'), 'retry');
    retry.focus();
    click(retry);
    expect(document.activeElement).toBe(retry);
    expect(retry.getAttribute('aria-busy')).toBe('true');
    expect(textOf(q('[role="status"]', target))).toContain('Reloading measurements');
    click(retry);
    expect(reads).toHaveBeenCalledTimes(2);
    pending.reject(failure);
    await until(() => !retry.hasAttribute('aria-busy'), 'retry ready again');
    expect(document.activeElement).toBe(retry);
    click(retry);
    await until(() => q('.tp-row', target), 'measurements');
    expect(document.activeElement).toBe(q('#throughput-title', target));
    expect(q('.tp-reload', target)).toBeNull();
  });

  it('reports only the probe when automatic recovery supersedes the throughput read', async () => {
    const api = setupHub(), back = signal(0);
    vi.spyOn(hub, 'back', 'get').mockImplementation(() => back.get());
    const reads = vi.spyOn(api, 'throughput'), first = deferred<never>(), replacement = deferred<never>();
    const { target } = mountView(() => <Throughput benchmark />);
    await until(() => q('.tp-row', target), 'initial measurements');
    reads.mockReturnValueOnce(first.promise).mockReturnValueOnce(replacement.promise);
    click(btn(target, 'Measure now'));
    await until(() => reads.mock.calls.length === 2, 'post-probe read');
    back.set(1); flush();
    expect(reads).toHaveBeenCalledTimes(3);
    await until(() => toast.items.length, 'probe notification');
    expect(toast.items[0]).toMatchObject({ tone: 'info', title: 'Probe complete', detail: expect.stringContaining('320 px') });
    replacement.reject(new Error('offline'));
    await until(() => q('.tp-reload', target), 'stale warning');
    expect(qa('.tp-row', target)).toHaveLength(3);
    expect(toast.items).toHaveLength(1);
  });

  it('marks old throughput results after a successful probe and retries only the read', async () => {
    const api = new MockApi('normal', 0);
    const reads = vi.spyOn(api, 'throughput'), probes = vi.spyOn(api, 'benchmark');
    setupHub(api);
    const { target } = mountView(() => <Throughput benchmark />);
    const rows = () => qa('.tp-row', target).map(textOf);
    await until(() => rows().length === 3, 'initial measurements');
    const initial = rows();
    reads.mockRejectedValueOnce(new ApiError(503, 'offline', 'offline'));
    click(btn(target, 'Measure now'));
    await until(() => toast.items.length, 'probe result');
    expect(rows()).toEqual(initial);
    expect(textOf(q('[role="status"]', target))).toContain('Showing previous results');
    expect(toast.items[0]).toMatchObject({ tone: 'info', detail: expect.stringContaining('320 px') });

    click(btn(target, 'Reload measurements'));
    await until(() => rows().length === 4, 'refreshed measurements');
    expect(rows()[0]).toContain('320 px');
    expect(q('[role="status"]', target)).toBeNull();
    expect(reads).toHaveBeenCalledTimes(3);
    expect(probes).toHaveBeenCalledTimes(1);
  });

  it('verifies Throughput table/phone/probes/guards and Appearance theme switching, imports, overflow (#382), quota & fonts cleanup', async () => {
    const rowsOf = (root: HTMLElement) => qa('.tp-row', root).map(textOf);
    const cellsOf = (root: HTMLElement) => { const heads = qa('#throughput thead th', root).map((th) => th.textContent!.trim()); return qa('.tp-row', root).map((r) => Object.fromEntries(qa('td', r).map((td, i) => [heads[i], textOf(td)]))); };
    const tab = (root: HTMLElement, name: string) => qa<HTMLElement>('#throughput [role="radio"]', root).find((b) => b.textContent?.startsWith(name))!;
    const measureBtn = (root: HTMLElement) => qa<HTMLButtonElement>('button', root).find((b) => /Measure now|Measuring/.test(b.textContent ?? ''));
    const mountBench = async (api = new MockApi('normal', 0), benchmark = true) => { setupHub(api); const res = mountView(() => <Throughput benchmark={benchmark} />, { flush: false }); await until(() => q('.tp-row', res.target), 'rows'); return { ...res, api }; };

    const { target } = await mountBench();
    expect([qa('#throughput thead th', target).map((th) => th.textContent?.trim()), tab(target, 'Training').textContent, tab(target, 'Inference').textContent, rowsOf(target).length]).toEqual([['Device', 'Architecture', 'Image size', 'Batch', 'Precision', 'img/s', 'Range', 'Source', 'Updated'], 'Training3', 'Inference2', 3]);
    expect(cellsOf(target)[0]).toMatchObject({ Device: 'GPU 0', Architecture: 'folo-n', 'Image size': '640 px', Batch: '16', Precision: 'f32', 'img/s': '212', Range: '205–220', Source: 'Measured · 99 samples' });
    expect(cellsOf(target)[0]!.Updated).toMatch(/^\d+m ago$/); click(tab(target, 'Inference'));
    expect([rowsOf(target).length, qa('#throughput thead th', target).map((th) => th.textContent?.trim()).includes('Latency')]).toEqual([2, true]);
    const other = qa<HTMLElement>('.tp-row', target).find((r) => r.textContent?.includes('RTX 3060'))!;
    expect([other.classList.contains('other'), /Measured on RTX 3060 · \d+ samples?( \(probes\))? · not used here/.test(other.textContent ?? ''), q('[title]', other)?.getAttribute('title')?.includes('Measured on another GPU (RTX 3060), so not used for this one')]).toEqual([true, true, true]);

    nextSub(); setViewportWidth(390); const { target: tPh } = await mountBench();
    expect([q('#throughput table', tPh), rowsOf(tPh).length, rowsOf(tPh)[0]]).toEqual([null, 3, expect.stringMatching(/^folo-n 640 px · batch 16 · f32 99 samples · \d+m ago 212 img\/s 205–220$/)]);
    click(tab(tPh, 'Inference')); expect([rowsOf(tPh).length, rowsOf(tPh).find((r) => r.includes('RTX 3060'))?.includes('measured on another GPU')]).toEqual([2, true]);

    nextSub(); const api1 = new MockApi('normal', 0), gate = deferred(), real = api1.benchmark.bind(api1);
    vi.spyOn(api1, 'benchmark').mockImplementation(async (b) => { await gate.promise; return real(b); });
    const { target: t1 } = await mountBench(api1); click(measureBtn(t1)!); expect([measureBtn(t1)!.getAttribute('aria-busy'), !!q('.tp-status[role="status"]', t1)]).toEqual(['true', true]);
    gate.resolve(); await until(() => rowsOf(t1).length === 4, 'probe row'); expect([q('.tp-status', t1), tab(t1, 'Inference').textContent]).toEqual([null, 'Inference3']);
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Measured' });
    expect(cellsOf(t1)[0]).toMatchObject({ Architecture: 'folo-n', 'Image size': '320 px', Batch: '16', Precision: 'f32', Source: 'Measured · 1 sample (a probe)' });

    nextSub(); const api2 = new MockApi('normal', 0); await api2.createRun({ ...((await api2.runs())[0]!.config as TrainConfig), name: 'busy' });
    const { target: t2 } = await mountBench(api2); measureBtn(t2)!.click(); const err = await until(() => q('.tp-status.err', t2), 'error'); expect([err.getAttribute('role'), err.textContent?.includes('busy')]).toEqual(['alert', true]);
    nextSub(); expect(measureBtn((await mountBench(new MockApi('normal', 0), false)).target)).toBeUndefined();
    nextSub(); setupHub('no-throughput'); const { target: t4 } = mountView(() => <Settings />, { flush: false }); await until(() => q('#system .cap', t4), 'System panel'); expect(q('#throughput', t4)).toBeNull();
    nextSub(); setupHub('normal'); const { target: t5 } = mountView(() => <Settings />, { flush: false }); await until(() => q('#throughput .tp-row', t5), 'Throughput panel');

    nextSub(); const api6 = new MockApi('normal', 0), tpSpy = vi.spyOn(api6, 'throughput'), [g1, g2] = [deferred(), deferred()], real6 = api6.benchmark.bind(api6);
    const spy = vi.spyOn(api6, 'benchmark').mockImplementationOnce(async (b) => { await g1.promise; return real6(b); });
    const { target: t6 } = await mountBench(api6); click(measureBtn(t6)!); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBe('true');
    hub.epoch++; flush(); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBeNull(); await tpSpy.mock.results.at(-1)!.value; flush(); const tpAfterEpoch = tpSpy.mock.calls.length;
    g1.resolve(); await spy.mock.results[0]!.value; await new Promise((r) => setTimeout(r, 0)); flush(); expect([tpSpy.mock.calls.length, toast.items]).toEqual([tpAfterEpoch, []]);
    spy.mockImplementationOnce(async (b) => { await g2.promise; return real6(b); }); click(measureBtn(t6)!); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBe('true');
    const tpBeforeConnect = tpSpy.mock.calls.length; hub.mode = 'connecting'; flush(); expect([measureBtn(t6)!.disabled, measureBtn(t6)!.getAttribute('aria-busy')]).toEqual([true, null]);
    measureBtn(t6)!.click(); expect(spy).toHaveBeenCalledTimes(2); g2.resolve(); await spy.mock.results[1]!.value; await new Promise((r) => setTimeout(r, 0)); flush(); expect([tpSpy.mock.calls.length, toast.items]).toEqual([tpBeforeConnect, []]);

    const select = (root: HTMLElement, mode: 'dark' | 'light') => q<HTMLSelectElement>(`#appearance-${mode}`, root)!;
    const importFiles = async (root: HTMLElement, files: [string, string][]) => {
      const input = q<HTMLInputElement>('#appearance input[type="file"]', root)!;
      Object.defineProperty(input, 'files', { configurable: true, value: files.map(([name, body]) => new File([body], name, { type: 'application/json' })) });
      input.dispatchEvent(new Event('change', { bubbles: true })); await until(() => q('#appearance .result', root)?.textContent?.includes(files[0]![0]), 'import results');
    };
    nextSub(); resetThemes(); const { target: ta1 } = mountView(() => <Appearance />);
    expect([qa('#appearance .s-name', ta1).map((n) => n.textContent), [...select(ta1, 'dark').options].map((o) => o.textContent), [...select(ta1, 'light').options].map((o) => o.value), q('#appearance', ta1)!.textContent?.includes('Used when the theme is Dark, or System while your system is dark.'), select(ta1, 'dark').getAttribute('aria-describedby'), q('label[for="appearance-light"]', ta1)?.textContent]).toEqual([['Theme', 'Dark theme', 'Light theme', 'Custom themes'], ['Dark', 'Midnight', 'Dim', 'High contrast dark'], ['light', 'paper', 'contrast-light'], true, 'appearance-dark-desc', 'Light theme']);
    chooseOpt(select(ta1, 'light'), 'paper'); expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id, qa('[role="radio"]', ta1).map((r) => r.getAttribute('aria-checked'))]).toEqual(['light', 'paper', 'paper', ['false', 'true', 'false']]);
    prefs.theme = 'system'; flush(); chooseOpt(select(ta1, 'dark'), 'dim'); expect([prefs.theme, prefs.darkTheme]).toEqual(['system', 'dim']);

    nextSub(); resetThemes(); const { target: ta2 } = mountView(() => <Appearance />);
    chooseOpt(select(ta2, 'light'), 'light'); expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id]).toEqual(['dark', 'light', 'dark']);
    prefs.installThemes([parsed('n.json', night)]); prefs.useTheme('night'); flush(); expect(select(ta2, 'dark').value).toBe('night');
    prefs.removeTheme('night'); flush(); expect([prefs.darkTheme, select(ta2, 'dark').value]).toEqual(['night', 'dark']);
    prefs.theme = 'light'; flush(); chooseOpt(select(ta2, 'dark'), 'dark'); expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['light', 'night', 'light']);
    chooseOpt(select(ta2, 'dark'), 'midnight'); expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['dark', 'midnight', 'midnight']);

    nextSub(); resetThemes(); const { target: ta3 } = mountView(() => <Appearance />); expect(q('#appearance .themes', ta3)).toBeNull();
    await importFiles(ta3, [['night.json', themeJson()], ['typo.json', themeJson({ id: 'typo', color: { bg: { ap: '#000000' } } })], ['notes.txt', 'hello']]);
    const badJsonMsg = (() => { try { JSON.parse('hello'); return ''; } catch (e) { return (e as Error).message; } })();
    expect(qa('#appearance .result', ta3).map((r) => [r.textContent, r.classList.contains('bad')])).toEqual([['Installed Night (night.json)', false], ['typo.json: color.bg.ap: not a colour token', true], [`notes.txt: not valid JSON (${badJsonMsg})`, true]]);
    const item = q('#appearance .themes li', ta3)!; expect([q('.t-name', item)?.textContent, item.textContent?.includes('based on Midnight'), [...select(ta3, 'dark').options].map((o) => o.value), select(ta3, 'dark').querySelector('optgroup')?.label]).toEqual(['Night', true, ['dark', 'midnight', 'dim', 'contrast-dark', 'night'], 'Custom']);
    await importFiles(ta3, [['night-2.json', themeJson({ name: 'Night two' })]]); expect(q('#appearance .result', ta3)?.textContent).toBe('Replaced Night two (night-2.json)');
    click(q<HTMLButtonElement>('#appearance button[aria-label="Remove Night two"]', ta3)!); expect([prefs.customThemes, q('#appearance .themes', ta3)]).toEqual([[], null]);
    await importFiles(ta3, [['zulu.json', themeJson({ id: 'zulu', name: 'Zulu' })]]); await importFiles(ta3, [['amber.json', themeJson({ id: 'amber', name: 'Amber', mode: 'light', base: 'paper' })]]);
    expect(qa('#appearance .themes .t-name', ta3).map((n) => n.textContent)).toEqual(['Amber', 'Zulu']);
    const removeAmber = q<HTMLButtonElement>('#appearance button[aria-label="Remove Amber"]', ta3)!; removeAmber.focus(); click(removeAmber); await Promise.resolve();
    expect(document.activeElement).toBe(q<HTMLButtonElement>('#appearance button[aria-label="Remove Zulu"]', ta3));
    click(document.activeElement as HTMLButtonElement); await Promise.resolve(); expect(document.activeElement?.textContent?.trim()).toBe('Import theme…');

    const long = 'Night shift with the long name', desc = (r: HTMLElement) => q('#appearance-dark-desc', r)!; let perChar = 10;
    const setupOverflow = (charWidth: number) => { resetThemes(); perChar = charWidth; vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: (t: string) => ({ width: t.length * perChar }) } as unknown as CanvasRenderingContext2D); vi.spyOn(HTMLSelectElement.prototype, 'clientWidth', 'get').mockReturnValue(100); vi.stubGlobal('ResizeObserver', class { constructor(private cb: () => void) {} observe() { this.cb(); } disconnect() {} }); prefs.installThemes([parsed('n.json', { ...night, name: long }), parsed('s.json', { ...night, id: 'short', name: 'Short' })]); prefs.useTheme('night'); };
    nextSub(); setupOverflow(10); const { target: to1 } = mountView(() => <Appearance />);
    expect([q('.whole', desc(to1))?.textContent, select(to1, 'dark').getAttribute('aria-describedby')]).toEqual([`Chosen: ${long}`, 'appearance-dark-desc']);
    chooseOpt(select(to1, 'dark'), 'short'); expect([q('.whole', desc(to1)), desc(to1).textContent]).toEqual([null, 'Used when the theme is Dark, or System while your system is dark.']);
    nextSub(); setupOverflow(2); const fonts = new EventTarget(); stubDescriptor(document, 'fonts', { value: fonts, writable: true }); const { target: to2 } = mountView(() => <Appearance />);
    expect(q('.whole', desc(to2))).toBeNull(); perChar = 10; fonts.dispatchEvent(new Event('loadingdone')); flush(); expect(q('.whole', desc(to2))?.textContent).toBe(`Chosen: ${long}`);
    nextSub(); resetThemes(); vi.spyOn(prefs, 'installThemes').mockImplementationOnce(() => { throw new Error('boom'); }); const { target: to3 } = mountView(() => <Appearance />);
    await importFiles(to3, [['night.json', themeJson()]]); expect(q('#appearance .result', to3)?.textContent).toBe("night.json: couldn't import (boom)");
    await importFiles(to3, [['dusk.json', themeJson({ id: 'dusk', name: 'Dusk' })]]); expect(q('#appearance .result', to3)?.textContent).toBe('Installed Dusk (dusk.json)');
    nextSub(); resetThemes(); let refuse = true; const realLS = localStorage;
    vi.stubGlobal('localStorage', { getItem: (k: string) => realLS.getItem(k), setItem: (k: string, v: string) => { if (refuse && k === 'folo.themes') throw new DOMException('full', 'QuotaExceededError'); realLS.setItem(k, v); }, removeItem: (k: string) => realLS.removeItem(k), clear: () => realLS.clear(), key: (i: number) => realLS.key(i), get length() { return realLS.length; } });
    const { target: to4 } = mountView(() => <Appearance />); expect(q('#appearance .unsaved', to4)).toBeNull();
    await importFiles(to4, [['night.json', themeJson()]]); expect([q('#appearance .unsaved', to4)?.textContent, qa('#appearance .themes .t-name', to4).map((n) => n.textContent)]).toEqual(["Couldn't save to this browser's storage; your custom themes last until you close this tab.", ['Night']]);
    chooseOpt(select(to4, 'dark'), 'night'); expect(prefs.activeTheme.id).toBe('night');
    refuse = false; await importFiles(to4, [['dusk2.json', themeJson({ id: 'dusk2', name: 'Dusk 2' })]]); expect(q('#appearance .unsaved', to4)).toBeNull();
    nextSub(); resetThemes(); const active = new Set<EventListenerOrEventListenerObject>();
    stubDescriptor(document, 'fonts', { value: { addEventListener: (_: string, fn: EventListenerOrEventListenerObject) => active.add(fn), removeEventListener: (_: string, fn: EventListenerOrEventListenerObject) => active.delete(fn) }, writable: true });
    for (let visit = 0; visit < 3; visit++) { const v = mountView(() => <Appearance />); expect(active.size).toBe(2); v.unmount(); expect(active.size).toBe(0); }
  });
});

describe('Settings › Cloud & ConnectDialog', () => {
  const openCloud = (api: MockApi) => (setupHub(api), mountView(() => <Cloud />, { flush: false }));
  const cxNames = (root: HTMLElement) => qa('.cx-name', root).map(textOf);
  const clickFooter = (d: ParentNode, label: string) => click(btn(q('footer', d)!, label));
  const pickRadio = (d: ParentNode, label: string) => click(qa<HTMLButtonElement>('[role="radio"]', d).find((r) => textOf(r) === label)!);
  const openConnect = async (api = new MockApi('normal', 0)) => {
    const res = openCloud(api); await until(() => { const b = findByText(res.target, 'Connect'); return b && !b.disabled ? b : null; }, 'Connect');
    btn(res.target, 'Connect').click(); return { ...res, d: (await until(() => openDlg()?.querySelector('input') && openDlg(), 'connect dialog'))! };
  };

  it('lists connections/instances, validates ConnectDialog secrets, confirms Disconnect/Terminate, and isolates races/polling (#309)', async () => {
    const { target: t1 } = openCloud(new MockApi('normal', 0)), li = (await until(() => q('.cx-row .cx-name', t1), 'connection')).closest('li')!;
    expect([textOf(q('.cx-name', li)), qa('.cx-meta .ui-meta > span', li).map(textOf), Boolean(findByText(li, 'Check') && findByText(li, 'Disconnect'))]).toEqual(['RunPod', ['you@example.com', 'Balance $42.17', 'checked 3m ago'], true]);
    const inst = await until(() => q('table.inst tbody tr', t1), 'instances'); expect([inst.classList.contains('ended'), textOf(q('.run a', inst)), textOf(q('.st', inst)), findByText(inst, 'Terminate')]).toEqual([true, 'shapes-m', 'Terminated', undefined]);

    nextSub(); const { target: t2 } = openCloud(new MockApi('cloud-none', 0)); await until(() => textOf(q('#cloud', t2)).includes('No cloud connected'), 'empty state');
    expect([qa('#cloud button', t2).filter((b) => textOf(b) === 'Connect').length, q('#cloud-instances', t2)]).toEqual([1, null]);

    nextSub(); const { target: t3 } = openCloud(new MockApi('cloud-trouble', 0)), err = await until(() => q('.cx-error', t3), 'error');
    expect([textOf(err).includes('RunPod rejected this API key'), !!findByText(err.closest('li')!, 'Check again')]).toEqual([true, true]);
    const callout = await until(() => q('#cloud-instances .callout', t3), 'callout'), tr = q('table.inst tbody tr', t3)!;
    expect([callout.getAttribute('role'), qa('.ident', callout).map(textOf), textOf(q('.st', tr)), !!findByText(tr, 'Terminate')]).toEqual(['alert', ['folo-run_c3d5-4c1a', 'k2x9wq7m3fz1'], 'Terminating', true]);

    nextSub(); const api4 = new MockApi('normal', 0), gate = deferred(), realCheck = api4.checkCloudConnection.bind(api4);
    vi.spyOn(api4, 'checkCloudConnection').mockImplementation(async (id) => { await gate.promise; return { ...(await realCheck(id)), balance_usd: 40.5 }; });
    const { target: t4 } = openCloud(api4), li4 = (await until(() => q('.cx-row .cx-name', t4), 'connection')).closest('li')!;
    click(btn(li4, 'Check')); expect(btn(li4, 'Check').getAttribute('aria-busy')).toBe('true'); gate.resolve(); await until(() => textOf(li4).includes('Balance $40.50'), 'refreshed row');

    nextSub(); const api5 = new MockApi('normal', 0), first = (await api5.cloudConnections())[0]!, second = { ...first, id: 'cc_second', name: 'Remote Box', provider: 'remote' };
    api5.cloudConnections = async () => [first, second]; const gates = new Map<string, () => void>();
    vi.spyOn(api5, 'checkCloudConnection').mockImplementation((id) => new Promise((ok) => gates.set(id, () => ok(id === first.id ? { ...first, balance_usd: 11 } : { ...second, balance_usd: 22 }))));
    const { target: t5 } = openCloud(api5); await until(() => qa('.cx-row .cx-name', t5).length === 2, 'two connections');
    const [btnA, btnB] = qa<HTMLElement>('.cx-row', t5).map((r) => btn(r, 'Check')); click(btnA!); click(btnB!); expect([btnA!.getAttribute('aria-busy'), btnB!.getAttribute('aria-busy')]).toEqual(['true', 'true']);
    gates.get(first.id)!(); await until(() => btnA!.getAttribute('aria-busy') !== 'true', 'first finished'); expect(btnB!.getAttribute('aria-busy')).toBe('true');
    gates.get(second.id)!(); await until(() => btnB!.getAttribute('aria-busy') !== 'true', 'second finished');

    nextSub(); const { d: d1 } = await openConnect(), key = q<HTMLInputElement>('input[type="password"]', d1)!;
    await until(() => document.activeElement === key, 'focus on key'); expect(qa('label', d1).map(textOf)).toEqual(expect.arrayContaining(['API key', 'Worker download URL Optional']));
    key.blur(); await submitForm(d1); await until(() => textOf(q('.msg.error', d1)) === 'Enter the API key.', 'required message'); await until(() => document.activeElement === key, 'focus on errored field'); expect(key.getAttribute('autocomplete')).toBe('off');
    typeIn(key, 'rpa_bad_SECRET_0042'); await submitForm(d1); const msg = await until(() => q(`#${key.id}-error`, d1), 'field error');
    expect([textOf(msg), key.getAttribute('aria-invalid'), toast.items, document.body.textContent?.includes('SECRET_0042'), JSON.stringify(localStorage).includes('SECRET_0042')]).toEqual(['RunPod rejected this key.', 'true', [], false, false]);

    nextSub(); const { target: tc2, d: d2 } = await openConnect(); typeIn(q<HTMLInputElement>('input[type="password"]', d2)!, 'rpa_live_key_7f3a'); await submitForm(d2);
    await until(() => toast.items.length, 'toast'); expect([toast.items[0], openDlg()]).toEqual([expect.objectContaining({ tone: 'success', title: 'Connected RunPod' }), null]);
    await until(() => cxNames(tc2).includes('RunPod 2'), 'new row'); expect(document.body.textContent).not.toContain('rpa_live_key_7f3a');

    nextSub(); const { d: d3 } = await openConnect(); typeIn(q<HTMLInputElement>('input[type="password"]', d3)!, 'rpa_typed_first');
    pickRadio(d3, 'Remote FOLO server'); expect(qa('label', d3).map(textOf)).toEqual(expect.arrayContaining(['Server URL', 'Token Optional', 'Name Optional']));
    pickRadio(d3, 'RunPod'); expect(q<HTMLInputElement>('input[type="password"]', d3)!.value).toBe('');

    nextSub(); const ac4 = new MockApi('normal', 0); vi.spyOn(ac4, 'connectCloud').mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 needs a token (it runs with `--token`)'));
    const { d: d4 } = await openConnect(ac4); pickRadio(d4, 'Remote FOLO server'); typeIn(q<HTMLInputElement>('input[type="text"]', d4)!, 'http://10.0.0.5:7878');
    const tok = q<HTMLInputElement>('input[type="password"]', d4)!; await submitForm(d4); expect(textOf(await until(() => q(`#${tok.id}-error`, d4), 'field error'))).toBe('The server at 10.0.0.5 needs a token (it runs with --token).');
    vi.mocked(ac4.connectCloud).mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 rejected the token'));
    typeIn(tok, 'wrong'); await submitForm(d4); await until(() => textOf(q(`#${tok.id}-error`, d4)) === 'Remote FOLO server rejected this token.', 'rejection');

    nextSub(); const { target: tc5, d: d5 } = await openConnect(new MockApi('cloud-none', 0)); pickRadio(d5, 'Remote FOLO server');
    const urlInput = q<HTMLInputElement>('input[type="text"]', d5)!; typeIn(urlInput, 'http://127.0.0.1:99999'); await submitForm(d5);
    const err5 = await until(() => q(`#${urlInput.id}-error`, d5), 'URL error'); expect([openDlg() === d5, textOf(err5), urlInput.getAttribute('aria-invalid'), cxNames(tc5).length]).toEqual([true, 'The server URL is not a valid URL.', 'true', 0]);

    nextSub(); const { target: td1 } = openCloud(new MockApi('cloud-training', 0)), lid1 = (await until(() => q('.cx-row .cx-name', td1), 'connection')).closest('li')!;
    btn(lid1, 'Disconnect').click(); const dd1 = (await until(openDlg, 'dialog'))!; clickFooter(dd1, 'Disconnect');
    expect([textOf(await until(() => q('[role="alert"] [data-notice]', dd1), 'refusal')).includes('RunPod has a live instance, folo-run_c7b1-9d03'), toast.items]).toEqual([true, []]); clickFooter(dd1, 'Cancel');
    const row = await until(() => qa('table.inst tbody tr', td1).find((r) => findByText(r, 'Terminate')), 'live instance');
    expect([textOf(q('.st', row)), textOf(row).includes('stop request at')]).toEqual(['Running', true]); btn(row, 'Terminate').click();
    const dd2 = (await until(openDlg, 'dialog'))!, desc = textOf(q('header p', dd2));
    expect([desc.includes('fasteners-l'), desc.includes('Billing continues until RunPod confirms it is stopped'), desc.includes('is shut down now')]).toEqual([true, true, false]);
    await until(() => document.activeElement?.hasAttribute('data-safe'), 'safe button focused'); clickFooter(dd2, 'Terminate'); await until(() => toast.items.length, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'info', title: 'Terminating the RTX 4090' }); await until(() => textOf(q('table.inst tbody tr .st', td1)) === 'Terminating', 'new state');

    nextSub(); const { target: td3 } = openCloud(new MockApi('cloud-trouble', 0)), r3 = await until(() => q('table.inst tbody tr', td3), 'unconfirmed instance');
    expect(textOf(q('.st', r3))).toBe('Terminating'); btn(r3, 'Terminate').click();
    const dd3 = (await until(openDlg, 'retry terminate dialog'))!, desc3 = textOf(q('header p', dd3));
    expect([textOf(q('header h2', dd3)), desc3.includes('asks RunPod again to terminate the RTX 4090'), desc3.includes('Billing may continue until RunPod confirms it is stopped'), desc3.includes('is shut down now'), !!findByText(q('footer', dd3)!, 'Cancel')]).toEqual(['Retry termination?', true, true, false, true]);

    nextSub(); const ap4 = new MockApi('normal', 0), realProv = ap4.cloudProviders.bind(ap4); let fail4 = true;
    ap4.cloudProviders = () => (fail4 ? Promise.reject(new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no list of providers).')) : realProv()); ap4.cloudConnections = async () => [];
    const { target: tp4 } = openCloud(ap4), err4 = await until(() => qa('.state', tp4).find((e) => textOf(e).includes('Could not load the cloud providers')), 'error');
    expect([textOf(err4).includes('unexpected shape'), btn(tp4, 'Connect').disabled]).toEqual([true, true]); fail4 = false; btn(err4, 'Retry').click();
    await until(() => !textOf(tp4).includes('Could not load the cloud providers') && !btn(tp4, 'Connect').disabled, 'recovered');

    nextSub(); const ap5 = new MockApi('normal', 0), [rp5, rc5] = [ap5.cloudProviders.bind(ap5), ap5.cloudConnections.bind(ap5)]; let fail5 = true;
    ap5.cloudProviders = () => (fail5 ? Promise.reject(new ApiError(503, 'offline', 'server down')) : rp5()); ap5.cloudConnections = () => (fail5 ? Promise.reject(new ApiError(503, 'offline', 'server down')) : rc5());
    const { target: tp5 } = openCloud(ap5), err5p = await until(() => qa('.state', tp5).find((e) => textOf(e).includes('Could not load cloud settings')), 'cloud error');
    expect(qa('#cloud .state', tp5)).toHaveLength(1); fail5 = false; btn(err5p, 'Retry').click(); await until(() => cxNames(tp5).length > 0, 'connections loaded'); expect(q('#cloud .state', tp5)).toBeNull();

    nextSub(); const ar1 = new MockApi('normal', 0), gRej = deferred<never>(); vi.spyOn(ar1, 'connectCloud').mockImplementation(() => gRej.promise);
    const { d: dr1 } = await openConnect(ar1); typeIn(q<HTMLInputElement>('input[type="password"]', dr1)!, 'rpa_in_flight'); await submitForm(dr1);
    pickRadio(dr1, 'Remote FOLO server'); gRej.reject(new ApiError(422, 'cloud_auth_failed', 'bad runpod key')); await flushMicro(2); expect([q('.msg.error', dr1), q('.err', dr1)]).toEqual([null, null]);

    nextSub(); const ar2 = new MockApi('normal', 0), real2 = ar2.connectCloud.bind(ar2), gOk = deferred(); vi.spyOn(ar2, 'connectCloud').mockImplementation(async (req) => { await gOk.promise; return real2(req); });
    const { target: tr2, d: dr2 } = await openConnect(ar2); typeIn(q<HTMLInputElement>('input[type="password"]', dr2)!, 'rpa_deferred_ok'); await submitForm(dr2);
    pickRadio(dr2, 'Remote FOLO server'); const url2 = q<HTMLInputElement>('input[type="text"]', dr2)!; typeIn(url2, 'http://10.0.0.9:7878');
    gOk.resolve(); await until(() => cxNames(tr2).includes('RunPod 2'), 'committed row'); expect([toast.items[0], openDlg() === dr2, url2.value]).toEqual([expect.objectContaining({ tone: 'success', title: 'Connected RunPod' }), true, 'http://10.0.0.9:7878']);

    nextSub(); const ar3 = new MockApi('normal', 0), base = (await ar3.cloudConnections())[0]!, [connB, connC] = [{ ...base, id: 'cc_b', name: 'Server B', provider: 'remote' }, { ...base, id: 'cc_c', name: 'Server C', provider: 'remote' }];
    ar3.cloudConnections = async () => [base, connB, connC]; const discGates = new Map<string, ReturnType<typeof deferred<void>>>(); vi.spyOn(ar3, 'disconnectCloud').mockImplementation((id) => { const g = deferred(); discGates.set(id, g); return g.promise; });
    const inst0 = (await ar3.cloudInstances())[0]!, [instA, instB] = [{ ...inst0, id: 'ci_a', name: 'pod-a', status: 'running' as const }, { ...inst0, id: 'ci_b', name: 'pod-b', status: 'running' as const }];
    ar3.cloudInstances = async () => [instA, instB]; const termGates = new Map<string, ReturnType<typeof deferred<typeof instA>>>(); vi.spyOn(ar3, 'terminateCloudInstance').mockImplementation((id) => { const g = deferred<typeof instA>(); termGates.set(id, g); return g.promise; });
    const { target: tr3 } = openCloud(ar3); await until(() => qa('.cx-row .cx-name', tr3).length === 3, 'three connections');
    const cxRows = () => qa<HTMLElement>('.cx-row', tr3), startAndDismiss = async (r: HTMLElement, action: string, cancel: string) => { btn(r, action).click(); const dlg = (await until(openDlg, `${action} dialog`))!; clickFooter(dlg, action); clickFooter(dlg, cancel); };
    await startAndDismiss(cxRows()[0]!, 'Disconnect', 'Cancel'); btn(cxRows()[1]!, 'Disconnect').click(); let d3r = (await until(openDlg, 'disconnect B'))!; expect(textOf(q('header', d3r))).toContain('Disconnect Server B?');
    discGates.get(base.id)!.resolve(); await until(() => !cxNames(tr3).includes('RunPod'), 'RunPod removed'); expect([openDlg() === d3r, textOf(q('header', d3r)).includes('Disconnect Server B?')]).toEqual([true, true]);
    clickFooter(d3r, 'Disconnect'); clickFooter(d3r, 'Cancel'); btn(cxRows().find((r) => textOf(r).includes('Server C'))!, 'Disconnect').click(); d3r = (await until(openDlg, 'disconnect C'))!;
    discGates.get(connB.id)!.reject(new ApiError(409, 'connection_in_use', 'Server B busy')); await flushMicro(2); expect([q('[role="alert"] [data-notice]', d3r), toast.items.some((t) => t.tone === 'error' && t.title === 'Could not disconnect Server B')]).toEqual([null, true]); clickFooter(d3r, 'Cancel');
    await until(() => qa('table.inst tbody tr', tr3).length === 2, 'two live instances'); const instRows = () => qa<HTMLElement>('table.inst tbody tr', tr3);
    await startAndDismiss(instRows()[0]!, 'Terminate', 'Keep it running'); btn(instRows()[1]!, 'Terminate').click(); d3r = (await until(openDlg, 'terminate B'))!;
    termGates.get(instA.id)!.resolve({ ...instA, status: 'terminating' as unknown as 'running' }); await until(() => textOf(q('.st', instRows()[0]!)) === 'Terminating', 'inst A terminating'); expect(openDlg()).toBe(d3r);

    nextSub(); const ar4 = new MockApi('cloud-training', 0), live4 = (await ar4.cloudInstances())[0]!, g4 = deferred<typeof live4>(); vi.spyOn(ar4, 'terminateCloudInstance').mockImplementation(() => g4.promise);
    const { target: tr4 } = openCloud(ar4), row4 = await until(() => qa('table.inst tbody tr', tr4).find((r) => findByText(r, 'Terminate')), 'live instance');
    btn(row4, 'Terminate').click(); clickFooter((await until(openDlg, 'terminate dialog'))!, 'Terminate'); hub.mode = 'connecting'; flush();
    expect([openDlg(), btn(tr4, 'Connect').disabled, btn(tr4, 'Check').disabled, btn(tr4, 'Disconnect').disabled, btn(row4, 'Terminate').disabled]).toEqual([null, true, true, true, true]);
    g4.resolve({ ...live4, status: 'terminating' }); await flushMicro(2); expect([toast.items, textOf(q('.st', row4))]).toEqual([[], 'Running']);
    hub.mode = 'mock'; flush(); btn(tr4, 'Connect').click(); await until(openDlg, 'connect dialog'); hub.epoch++; flush(); expect(openDlg()).toBeNull();

    nextSub(); vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const ar5 = new MockApi('cloud-training', 0), runsSpy = vi.spyOn(ar5, 'runs'); setupHub(ar5); mountRoot(() => { watched.source = new Resource((s) => hub.api.runs(s)); }); flush();
    await until(() => watched.source?.data, 'watched.source'); expect(runsSpy).toHaveBeenCalledTimes(1);
    const pollGate = deferred(), realInst = ar5.cloudInstances.bind(ar5); let instCalls = 0; const instSpy = vi.spyOn(ar5, 'cloudInstances').mockImplementation(async () => (++instCalls === 2 && (await pollGate.promise), realInst()));
    const { target: tr5, unmount } = openCloud(ar5); await until(() => q('table.inst tbody tr', tr5), 'live instance'); expect([runsSpy.mock.calls.length, instSpy.mock.calls.length]).toEqual([1, 1]);
    hub.mode = 'connecting'; flush(); vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(1);
    hub.mode = 'mock'; flush(); vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(2); vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(2);
    pollGate.resolve(); await Promise.resolve(); const cancelRaf = vi.spyOn(globalThis, 'cancelAnimationFrame'); click(btn(q('table.inst tbody tr', tr5)!, 'Terminate')); unmount(); expect(cancelRaf).toHaveBeenCalled();
  });

  it('wraps long code hints across all ConnectDialog providers without breaking copy-paste or short flags', async () => {
    const { d } = await openConnect();
    pickRadio(d, 'Google Colab');
    const creds = q<HTMLInputElement>('input[type="password"]', d)!;
    const hint = q(`#${creds.id}-hint`, d)!;
    const code = q('code.mono', hint)!;
    expect(code.textContent).toBe(
      'gcloud auth application-default login --client-id-file=client_secret.json --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory',
    );
    const shortSpans = qa('span.w:not(.long)', code).map((el) => el.textContent);
    const longSpans = qa('span.w.long', code).map((el) => el.textContent);
    expect(shortSpans).toEqual(expect.arrayContaining(['gcloud', 'application-default', '--client-id-file=', 'client_secret.json', '--scopes=', 'openid,']));
    expect(longSpans).toEqual([
      'https://www.googleapis.com/auth/cloud-platform,',
      'https://www.googleapis.com/auth/userinfo.email,',
      'https://www.googleapis.com/auth/colaboratory',
    ]);
    expect(qa('wbr', code).length).toBeGreaterThanOrEqual(5);

    for (const label of ['RunPod', 'Google Colab', 'Google Cloud', 'Remote FOLO server']) {
      pickRadio(d, label);
      const unbroken = qa('code.mono span.w:not(.long)', d).map((el) => el.textContent ?? '');
      expect(unbroken.every((t) => t.length <= 24), `${label}: ${unbroken.join(' ')}`).toBe(true);
    }

    const codeTextSrc = readFileSync(resolve(import.meta.dirname, '../../lib/ui/CodeText.tsx'), 'utf8');
    const fieldSrc = readFileSync(resolve(import.meta.dirname, '../../lib/ui/Field.tsx'), 'utf8');
    const cloudSrc = readFileSync(resolve(import.meta.dirname, 'Cloud.tsx'), 'utf8');
    expect([
      /\.w\.long\s*\{[^}]*white-space:\s*normal[^}]*overflow-wrap:\s*anywhere/.test(codeTextSrc),
      /\.field\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/.test(fieldSrc),
      /\.msg\s*\{[^}]*overflow-wrap:\s*anywhere/.test(fieldSrc),
      /\.form\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/.test(cloudSrc),
    ]).toEqual([true, true, true, true]);
  });
});
