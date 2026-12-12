// @vitest-environment happy-dom
// Consolidated unit and DOM suites for Settings: scroll-spy, capabilities/SIMD, diagnostics, ConnectionPanel, Throughput, Appearance, and Cloud.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import type { Capabilities, CloudField, CpuSimd, Gpu, TrainConfig } from '$lib/api/types';
import { parseThemeFile, THEME_FILE_MAX, type ParsedFile } from '$lib/design/themes';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { rank } from '$lib/shell/commandPalette/scoring';
import { watched } from '$lib/shell/runList';
import { themeCommands } from '$lib/shell/themeCommands';
import { toast } from '$lib/ui/toast';
import {
  btn, chooseOpt, click, deferred, findByText, flushMicro, mountRoot, mountView, onTeardown, q, qa,
  resetSubcase, saveRouteState, setViewportWidth, setupHub, stubClipboard, stubDescriptor, stubDialogEnv,
  submitForm, teardownRoute, textOf, typeIn, until,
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
import { sectionAt } from './spy';
import Throughput from './Throughput';

const initEnv = () => { stubDialogEnv(); hub.mode = 'mock'; hub.features = null; hub.serverMock = null; router.route = parse('#/settings'); };
const nextSub = () => { resetSubcase(); initEnv(); };
beforeEach(() => { saveRouteState(); initEnv(); });
afterEach(teardownRoute);

const openDlg = () => document.querySelector<HTMLDialogElement>('dialog[open]');
const resetThemes = () => { for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id); prefs.useTheme('light'); prefs.useTheme('dark'); prefs.theme = 'dark'; };
const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight' };
const themeJson = (over: Record<string, unknown> = {}) => JSON.stringify({ ...night, ...over });
const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(JSON.stringify(v)) });

describe('Settings pure helpers: scroll-spy, capabilities, diagnostics, URLs & theme streaming', () => {
  const gpu: Gpu = { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 0, util: null };
  const on: Capabilities = { device: 'gpu:0', shader_f16: true, tensor_cores: { available: true, enabled: true, reason: null }, amp: { available: true, reason: null } };
  const offReason = 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)';
  const simd = (over: Partial<CpuSimd> = {}): CpuSimd => ({ avx2: false, avx_vnni: false, avx512_vnni: false, neon: false, int8_fast: false, int8_kernel: 'portable', ...over });

  it('tracks scroll-spy sections and formats capabilityRows across GPU/Dx12/Metal/CPU, self-test failures, deviceSummary & SIMD tiers', () => {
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
    expect([metal[1]!.fix, metal[2]!.fix, metal[2]!.note.includes('See the command')]).toEqual([null, null, false]);
    expect(capabilityRows({ ...on, shader_f16: false }, [{ ...gpu, backend: 'dx12' }])[0]!.fix).toEqual({ say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve" });
    expect(capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: 'off: something new' } })[1]!.note).toBe('Off: something new.');

    const cpuRows = capabilityRows({ device: 'cpu', shader_f16: false, tensor_cores: { available: false, enabled: false, reason: 'off: no GPU' }, amp: { available: false, reason: 'needs a GPU' } });
    expect([cpuRows[0]!.state, cpuRows[0]!.fix, /CPU/.test(cpuRows[1]!.note), /trains on the CPU/.test(cpuRows[2]!.note)]).toEqual(['none', null, true, true]);
    expect([deviceSummary(on, [gpu], 'Ryzen'), deviceSummary({ device: 'cpu' }, [gpu], 'AMD Ryzen 9'), deviceSummary({ device: 'gpu:3' }, [gpu], '')]).toEqual(['NVIDIA GeForce RTX 4080 SUPER · Vulkan', 'AMD Ryzen 9', 'gpu:3']);

    const reason = 'off: the tensor-core self-test failed (results differ from the standard kernels)';
    const st = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason }, amp: { available: false, reason: `mixed-precision training (amp) needs a GPU with tensor cores: gpu:0 has tensor cores ${reason}` } });
    expect([st[1]!.fix, st[2]!.fix, st[2]!.note.includes('self-test failed'), st[2]!.note.includes('See the command under Tensor cores.')]).toEqual([{ say: 'To see why, run:', command: 'folo doctor --tensor-cores' }, null, true, true]);

    for (const [over, state, word, noteSub, forbidSimd] of [
      [{ avx2: true, avx_vnni: true, avx512_vnni: true, int8_fast: true, int8_kernel: 'AVX-512 VNNI (512-bit)' }, 'on', 'AVX-512 VNNI (512-bit)', 'AVX-512 VNNI, AVX-VNNI, AVX2', false],
      [{ avx2: true, int8_kernel: 'AVX2' }, 'on', 'AVX2', 'without hardware VNNI (AVX2)', false],
      [{}, 'none', 'portable', 'portable scalar kernel', false],
      [{ avx2: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: AVX2)', true],
      [{ neon: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: NEON)', true],
    ] as [Partial<CpuSimd>, 'on' | 'none', string, string, boolean][]) {
      const row = capabilityRows(on, [gpu], simd(over))[3]!;
      expect([row.id, row.label, row.state, row.word, row.note.includes(noteSub), forbidSimd && /SIMD accelerates/i.test(row.note)]).toEqual(['cpu_simd', 'CPU int8 SIMD', state, word, true, false]);
    }
  });

  it('sanitizes URLs, validates SystemInfo/addresses/fieldMessage, classifies ping errors & formats sanitized reports', () => {
    expect([
      sanitizeServerUrl('https://alice:supersecret@folo.example.com:8443/users/alice:pw@other/?token=xyz#frag'),
      sanitizeServerUrl('127.0.0.1:7878/'), sanitizeServerUrl('[::1]:7878/api'),
      sanitizeServerUrl('', 'http://localhost:5173/?secret=1'), sanitizeServerUrl('', 'null'), sanitizeServerUrl('', ''),
    ]).toEqual(['https://folo.example.com:8443', 'http://127.0.0.1:7878', 'http://[::1]:7878', 'http://localhost:5173', 'same-origin', 'same-origin']);
    for (const bad of [
      'C:\\Users\\alice\\private-folo', 'C:/Users/alice/private-folo', './private-folo', '../private-folo',
      'private-folo/data', ' https://example.com ', 'file:/home/alice/private-folo', '/etc/passwd',
      '\\\\server\\share\\secret', 'https://user\\@secret.com', 'http://bad host:7878', 'ftp://secret:pass@host/path', 'javascript:alert(1)',
    ]) expect(sanitizeServerUrl(bad), bad).toBe('(invalid URL)');

    expect([
      isSystemInfo({ status: 'ok' }), isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: 'yes' } }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: true, avx_vnni: true, avx512_vnni: false, neon: false, int8_fast: true, int8_kernel: 'AVX-VNNI' } }),
      isSystemInfo(null), resolveDeviceLabel({ status: 'ok' } as never),
    ]).toEqual([false, false, false, true, false, { id: '—', summary: 'Not loaded' }]);
    expect([
      safePingError(new ApiError(0, 'network', 'Failed to fetch', null, 'GET /api/system')),
      safePingError(new ApiError(503, 'unavailable', 'secret path C:/Users/alice/data https://u:p@h/?t=1', null, 'GET /api/system')),
      safePingError(new DOMException('timeout', 'TimeoutError')), safePingError(new Error('Invalid /api/system response')), safePingError(new Error('raw internal stack')),
      formatPing(null), formatPing(0.3), formatPing(14.6), formatPing(null, 'HTTP 503'),
      densityLabel('s'), densityLabel('m'), densityLabel('l'),
      mergeFeatures(['throughput', 'cloud', 'https://u:p@host/?t=1'], ['cloud', 'benchmark', '  ']),
    ]).toEqual(['Unreachable', 'HTTP 503', 'Timed out', 'Invalid response', 'Unreachable', 'Not measured', '<1 ms', '15 ms', 'Failed (HTTP 503)', 'Compact (S)', 'Medium (M)', 'Large (L)', ['benchmark', 'cloud', 'throughput']]);

    const report = formatDiagnosticsReport({
      studioVersion: '0.1.0', serverVersion: '0.4.2', mode: 'live', offline: false, serverMock: false,
      serverUrl: 'https://user:topsecret@gpu.internal:7878/users/alice:pw@h/?api_key=leak', origin: 'http://localhost:5173',
      deviceId: 'gpu:0', deviceSummary: 'RTX 4080 SUPER · Vulkan /home/alice/private-folo token=example-secret',
      cpuSimd: { kernel: 'AVX-512 VNNI (512-bit)', extensions: ['AVX-512 VNNI', 'AVX-VNNI', 'AVX2'] },
      features: ['cloud', 'throughput', 'bad feature/secret'], pingMs: null, pingErrorSafe: 'HTTP 503',
      themeMode: 'system', resolvedTheme: 'dark', themeName: 'Midnight', themeId: 'midnight',
      units: 'binary', gridDensity: 's', gridBoxes: false, viewport: '1440×900',
    });
    for (const line of [
      'FOLO Studio Diagnostics', '- Studio: 0.1.0', '- Server: folo serve 0.4.2 (live)', '- Endpoint: https://gpu.internal:7878',
      '- Ping (/api/system): Failed (HTTP 503)', '- Device: RTX 4080 SUPER · Vulkan [redacted] [redacted] (gpu:0)',
      '- CPU int8 SIMD: AVX-512 VNNI (512-bit) (AVX-512 VNNI, AVX-VNNI, AVX2)', '- Features: cloud, throughput',
      '- Theme: Midnight (midnight, system → dark)', '- Units: binary', '- Grid: Compact (S), boxes off', '- Viewport: 1440×900',
    ]) expect(report).toContain(line);
    for (const leaked of ['topsecret', 'alice:pw', 'private-folo', 'example-secret', 'api_key', 'bad feature']) expect(report).not.toContain(leaked);

    expect([serverAddress(' localhost:7915/ '), serverAddress('127.0.0.1:7915'), serverAddress('https://folo.example.com'), serverAddress('')]).toEqual(['http://localhost:7915', 'http://127.0.0.1:7915', 'https://folo.example.com', '']);
    for (const ok of ['localhost:7915', '', '[::1]:7878', 'https://folo.example.com/studio', 'https://folo.example.com/@team']) expect(addressProblem(serverAddress(ok)), ok).toBeNull();
    expect([addressProblem(serverAddress('ftp://x')), addressProblem(serverAddress('ftp://'))]).toEqual(['The server URL must start with http:// or https://.', 'The server URL must start with http:// or https://.']);
    for (const bad of [
      'http://a b', 'http://:7878', 'http://', 'http:///studio', '/studio', 'https:/localhost:7878', 'http://localhost:',
      'http://[::1]:', 'http://127.0.0.1:7878\\', 'http://127.0.0.1:7878\\api', 'http://@localhost', 'http://:@localhost',
      'http://localhost:99999', 'http://localhost:abc', 'http://localhost:0', 'http://[::1', 'http://127.0.0.1:7878?foo=1',
      'http://127.0.0.1:7878?', 'http://127.0.0.1:7878#section', 'http://user:pass@127.0.0.1:7878', 'javascript:alert(1)',
    ]) expect(addressProblem(serverAddress(bad)), bad).toBe('Use a full address like http://127.0.0.1:7878.');
    expect([
      fieldMessage({ key: 'url', label: 'Server URL' } as CloudField, '`url` must start with https:// or http://'),
      fieldMessage({ key: 'worker_base_url', label: 'Worker download URL' } as CloudField, '`worker_base_url` has no host'),
    ]).toEqual(['The server URL must start with https:// or http://.', 'The worker download URL has no host.']);
  });

  it('refuses oversized theme files unread, serializes concurrent picks, isolates malformed files & exposes themeCommands', async () => {
    const log: string[] = [];
    const file = (name: string, size: number, body: string, gate?: Promise<void>) => ({
      name, size,
      arrayBuffer: async () => { if (size > THEME_FILE_MAX) throw new Error('a refused file was read'); log.push(`read ${name}`); await gate; return new TextEncoder().encode(body).buffer; },
    }) as unknown as File;

    const pick = [file('a.json', 10, themeJson()), file('huge.json', THEME_FILE_MAX + 1, ''), file('b.json', 10, '{')];
    const files = readPicked(pick);
    expect((await files.next()).value).toMatchObject({ file: 'a.json', ok: true, theme: { id: 'night' } });
    expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toEqual({ file: 'huge.json', ok: false, error: '(file): larger than 1 MB; not a theme' });
    expect(log).toEqual(['read a.json']);
    expect((await files.next()).value).toMatchObject({ file: 'b.json', ok: false });
    expect([log, (await files.next()).done]).toEqual([['read a.json', 'read b.json'], true]);
    expect((await importPicked(pick)).map(resultText)).toEqual(['Installed Night (a.json)', 'huge.json: larger than 1 MB; not a theme', expect.stringMatching(/^b\.json: not valid JSON/)]);
    expect((await importPicked([file('edge.json', THEME_FILE_MAX, themeJson().padEnd(THEME_FILE_MAX, ' '))]))[0]).toMatchObject({ ok: true, replaced: true });

    resetThemes(); log.length = 0;
    const gate = deferred();
    const one = importPicked([file('first.json', 10, themeJson({ name: 'First' }), gate.promise)]);
    const two = importPicked([file('second.json', 10, themeJson({ name: 'Second' }))]);
    await new Promise((r) => setTimeout(r, 10));
    expect([log, prefs.customThemes.length]).toEqual([['read first.json'], 0]);
    gate.resolve();
    expect([(await one).map(resultText), (await two).map(resultText), prefs.customThemes.map((t) => t.name)]).toEqual([['Installed First (first.json)'], ['Replaced Second (second.json)'], ['Second']]);

    resetThemes();
    const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(400_000)}${']'.repeat(400_000)}}`;
    const gone = { name: 'gone.json', get size(): number { throw new Error('gone'); }, arrayBuffer: () => Promise.reject(new Error('never read')) } as unknown as File;
    const res = await importPicked([file('a.json', 10, themeJson()), file('deep.json', deep.length, deep), gone, file('b.json', 10, themeJson({ id: 'dusk', name: 'Dusk' }))]);
    expect([res.map(resultText), prefs.customThemes.map((t) => t.id)]).toEqual([['Installed Night (a.json)', 'deep.json: not valid JSON (nested too deep)', "gone.json: couldn't read (gone)", 'Installed Dusk (b.json)'], ['night', 'dusk']]);

    resetThemes(); prefs.installThemes([parsed('n.json', night)]);
    const items = themeCommands();
    expect(items.map((i) => i.label)).toEqual(['Theme: Dark', 'Theme: Midnight', 'Theme: Dim', 'Theme: High contrast dark', 'Theme: Night', 'Theme: Light', 'Theme: Paper', 'Theme: High contrast light']);
    expect([items.every((i) => i.scoped), rank(items, ''), rank(items, 'paper')[0]?.label, rank(items, 'theme').length, items[0]!.hint]).toEqual([true, [], 'Theme: Paper', items.length, ['Dark', 'in use']]);
    items.find((i) => i.label === 'Theme: Paper')!.run();
    expect([prefs.theme, prefs.lightTheme]).toEqual(['light', 'paper']);
    themeCommands().find((i) => i.label === 'Theme: Night')!.run();
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.base]).toEqual(['dark', 'night', 'midnight']);
  });
});

describe('Settings › ConnectionPanel', () => {
  const testAndExpect = async (root: HTMLElement, expected: string) => {
    btn(root, /Test/).click();
    return (await until(() => { const t = q('.test', root); return t?.textContent?.includes(expected) ? t : null; }, expected)).classList.contains('ok');
  };
  const stubLoc = (href: string, search: string) => { const assign = vi.fn(); vi.stubGlobal('location', { ...location, href, search, origin: 'http://127.0.0.1:7878', assign }); return assign; };

  it('clears results on edit, aborts superseded Tests, and suppresses stale Save toasts', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const { target: t1 } = mountView(() => <ConnectionPanel />), inp1 = q<HTMLInputElement>('#server-url', t1)!;
    typeIn(inp1, 'http://127.0.0.1:1'); await testAndExpect(t1, 'Cannot reach the FOLO server');
    typeIn(inp1, 'localhost:7915');
    expect([q('.test', t1), q('.msg.error', t1)]).toEqual([null, null]);
    nextSub();

    const signals: AbortSignal[] = [];
    vi.stubGlobal('fetch', (_url: string, init?: RequestInit) => {
      if (init?.signal) signals.push(init.signal);
      return new Promise<Response>((_, no) => init?.signal?.addEventListener('abort', () => no(new DOMException('aborted', 'AbortError')), { once: true }));
    });
    const { target: t2 } = mountView(() => <ConnectionPanel />), inp2 = q<HTMLInputElement>('#server-url', t2)!;
    typeIn(inp2, 'http://127.0.0.1:7878');
    inp2.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); flush();
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    inp2.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); flush();
    expect([signals.length, signals[0]!.aborted, signals[1]!.aborted]).toEqual([2, true, false]);
    typeIn(inp2, 'http://127.0.0.1:7879');
    expect(signals[1]!.aborted).toBe(true);
    nextSub();

    const connects: (() => void)[] = [];
    vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => connects.push(r)));
    const { target: t3 } = mountView(() => <ConnectionPanel />), inp3 = q<HTMLInputElement>('#server-url', t3)!;
    const saveBtn = () => qa<HTMLButtonElement>('.row-actions button', t3).at(-1)!;
    typeIn(inp3, 'http://127.0.0.1:7871'); click(saveBtn());
    typeIn(inp3, 'http://127.0.0.1:7872'); click(saveBtn());
    expect(connects).toHaveLength(2);
    hub.mode = 'connecting'; connects[0]!(); await flushMicro(2); expect(toast.items).toEqual([]);
    hub.mode = 'live'; hub.version = '0.1.0'; connects[1]!();
    await until(() => toast.items.length === 1, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Connected' });
  });

  it('classifies health/token checks accurately and toggles demo mode reload buttons', async () => {
    let answer = Response.json({ service: 'other' });
    vi.stubGlobal('fetch', async () => answer);
    const { target: t1 } = mountView(() => <ConnectionPanel />);
    for (const [resp, msg] of [
      [Response.json({ service: 'other' }), 'This address answered, but not as a FOLO server.'],
      [new Response('', { status: 401 }), 'This server asks for sign-in (401).'],
      [Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false }), 'Reachable: folo serve 0.1.0'],
    ] as const) { answer = resp; await testAndExpect(t1, msg); }
    nextSub();

    let head: number | 'reset' = 401;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!(url.endsWith('/api/runs') && init?.method === 'HEAD')) return Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false });
      if (head === 'reset') throw new TypeError('Failed to fetch');
      return new Response(null, { status: head });
    });
    const { target: t2 } = mountView(() => <ConnectionPanel />);
    for (const [h, msg, ok] of [
      [401, "This server needs a token (folo serve --token), which Studio can't send.", false],
      [403, 'This server refuses access (403).', false],
      ['reset', 'Reachable: folo serve 0.1.0, but access could not be confirmed.', false],
      [404, 'but access could not be confirmed.', false],
      [200, 'Reachable: folo serve 0.1.0', true],
    ] as const) { head = h; expect(await testAndExpect(t2, msg)).toBe(ok); }
    nextSub();

    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const assign = stubLoc('http://127.0.0.1:7878/#/settings', '');
    const { target: t3 } = mountView(() => <ConnectionPanel />);
    expect(findByText(t3, /Use demo data/)).toBeUndefined();
    await hub.connect(); flush();
    expect([hub.mode, q('.s-title', t3)?.textContent]).toEqual(['connecting', 'Server offline']);
    btn(t3, /Use demo data/).click();
    expect(assign).toHaveBeenCalledWith('http://127.0.0.1:7878/?mock=1#/settings');
    nextSub();

    const leaveBtn = (r: HTMLElement) => qa<HTMLButtonElement>('.row-actions button', r).find((b) => b.textContent?.includes('Leave demo data'));
    const assign2 = stubLoc('http://127.0.0.1:7878/?mock=1&scenario=error&keep=1#/settings', '?mock=1&scenario=error&keep=1');
    hub.mode = 'mock';
    const { target: t4 } = mountView(() => <ConnectionPanel />);
    expect(leaveBtn(t4)).toBeDefined();
    leaveBtn(t4)!.click();
    expect(assign2).toHaveBeenCalledWith('http://127.0.0.1:7878/?keep=1#/settings');
    hub.mode = 'live'; flush(); expect(leaveBtn(t4)).toBeUndefined();
    nextSub();

    const assign3 = stubLoc('http://127.0.0.1:7878/?mock=1#/settings', '?mock=1'); hub.mode = 'mock';
    leaveBtn(mountView(() => <ConnectionPanel />).target)!.click();
    expect(assign3).toHaveBeenCalledWith('http://127.0.0.1:7878/#/settings');
    nextSub();

    stubLoc('http://127.0.0.1:7878/#/settings', ''); hub.mode = 'mock';
    expect(leaveBtn(mountView(() => <ConnectionPanel />).target)).toBeUndefined();
  });
});

describe('Settings › DiagnosticsPanel', () => {
  it('renders live diagnostics, re-measures Ping, preserves hardware on refresh failures, and rejects invalid payloads', async () => {
    hub.version = '0.4.2';
    const api = new MockApi('normal', 0), base = await api.system();
    let call = 0, clock = 100;
    vi.spyOn(performance, 'now').mockImplementation(() => clock);
    vi.spyOn(api, 'system').mockImplementation(async () => (++call === 1 ? ((clock += 18), base) : ((clock += 7), { ...base, features: [...(base.features ?? []), 'custom_diag_flag'] })));
    setupHub(api); router.route = parse('#/settings?section=diagnostics');
    const { target: t1 } = mountView(() => <Settings />, { flush: false });
    const p1 = await until(() => { const p = q<HTMLElement>('#diagnostics', t1); return p?.textContent?.includes('18 ms') ? p : null; }, 'initial ping');
    for (const s of ['Built-in demo 0.4.2 (mock)', 'Medium (M)', 'CPU int8 SIMD', 'AVX-VNNI']) expect(p1.textContent).toContain(s);
    expect(q('nav.jump a.on', t1)?.getAttribute('href')).toBe('#/settings?section=diagnostics');
    btn(p1, 'Ping').click();
    await until(() => p1.textContent?.includes('7 ms'), 'manual ping');
    expect([p1.textContent?.includes('custom_diag_flag'), p1.querySelector('[role="status"]')?.textContent?.includes('7 ms')]).toEqual([true, true]);
    nextSub();

    const api2 = new MockApi('normal', 0), base2 = await api2.system(); let fail = false;
    vi.spyOn(api2, 'system').mockImplementation(async () => { if (fail) throw new ApiError(503, 'unavailable', 'Secret /home/alice/path down', null, 'GET /api/system'); return base2; });
    setupHub(api2);
    const { target: t2 } = mountView(() => <Settings />, { flush: false });
    const p2 = await until(() => { const p = q<HTMLElement>('#diagnostics', t2); return p?.textContent?.includes('gpu:0') ? p : null; }, 'device');
    fail = true; const pingBtn = btn(p2, 'Ping'); pingBtn.click();
    await until(() => q('.diag-err', p2), 'error');
    expect([p2.textContent?.includes('gpu:0'), q('[role="status"]', p2)?.textContent]).toEqual([true, 'Server ping failed: HTTP 503']);
    vi.spyOn(api2, 'system').mockResolvedValueOnce({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } } as never);
    pingBtn.click();
    await until(() => q('.diag-err', p2)?.textContent?.includes('Invalid /api/system response'), 'invalid');
    const live = q('[role="status"]', p2)!, seen: string[] = [];
    const obs = new MutationObserver(() => seen.push(live.textContent ?? ''));
    obs.observe(live, { characterData: true, childList: true, subtree: true }); onTeardown(() => obs.disconnect());
    vi.spyOn(api2, 'system').mockResolvedValueOnce({ status: 'ok' } as never); pingBtn.click();
    await until(() => seen.includes('Server ping failed: Invalid response'), 'repeated live mutation');
    nextSub();

    const api3 = new MockApi('normal', 0), base3 = await api3.system(); let mode: 'fail' | 'ok' = 'fail';
    vi.spyOn(api3, 'system').mockImplementation(async () => (mode === 'fail' ? Promise.reject(new ApiError(503, 'unavailable', 'Temporary outage', null, 'GET /api/system')) : { ...base3, features: ['manual_ping_feature'] }));
    setupHub(api3);
    const { target: t3 } = mountView(() => <Settings />, { flush: false });
    await until(() => q('#system .err', t3), 'initial System error');
    mode = 'ok'; const p3 = q<HTMLElement>('#diagnostics', t3)!; btn(p3, 'Ping').click();
    await until(() => p3.textContent?.includes('manual_ping_feature'), 'manual ping feature');
    mode = 'fail'; btn(q('#system', t3)!, /Retry/).click();
    await until(() => q('.diag-err', p3), 'retry error');
    expect([p3.textContent?.includes('manual_ping_feature'), p3.textContent?.includes('gpu:0')]).toEqual([true, true]);
  });

  it('aborts in-flight pings on reconnect and copies sanitized reports with error handling', async () => {
    const apiA = new MockApi('normal', 0), sysA = await apiA.system(), gate = deferred<typeof sysA>();
    let capturedSignal: AbortSignal | undefined;
    apiA.system = ((sig?: AbortSignal) => ((capturedSignal = sig), gate.promise)) as typeof apiA.system;
    setupHub(apiA);
    const p1 = q<HTMLElement>('#diagnostics', mountView(() => <DiagnosticsPanel initialPingMs={null} initialPingSeq={0} studioVersion="0.1.0" />).target)!;
    const pingBtn = btn(p1, 'Ping'); click(pingBtn); expect(capturedSignal?.aborted).toBe(false);
    hub.mode = 'connecting'; flush(); expect([capturedSignal?.aborted, pingBtn.disabled]).toEqual([true, true]);
    gate.resolve({ ...sysA, features: ['server_a_only'] }); await flushMicro(2);
    expect([p1.textContent?.includes('server_a_only'), q('[role="status"]', p1)?.textContent]).toEqual([false, '']);
    nextSub();

    vi.useFakeTimers();
    const apiB = new MockApi('normal', 0), sysB = await apiB.system();
    setupHub(apiB); prefs.serverUrl = 'http://admin:pw@127.0.0.1:7878/users/alice:pw@h/?token=secret';
    const writeText = stubClipboard();
    const p2 = q<HTMLElement>('#diagnostics', mountView(() => <DiagnosticsPanel system={sysB} systemError={new ApiError(503, 'unavailable', 'leak /home/alice/secret https://u:p@h/?t=1', null, 'GET /api/system')} initialPingMs={null} initialPingSeq={1} studioVersion="0.1.0" />).target)!;
    const copyBtn = () => qa<HTMLButtonElement>('button', p2).find((b) => /Copy diagnostics|Copied/.test(textOf(b)))!;
    copyBtn().click(); await until(() => textOf(copyBtn()) === 'Copied', 'Copied');
    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = writeText.mock.calls[0]![0] as string;
    for (const s of ['FOLO Studio Diagnostics', '- Endpoint: http://127.0.0.1:7878', '- Ping (/api/system): Failed (HTTP 503)']) expect(copied).toContain(s);
    for (const s of ['pw', 'secret', '/home/alice']) expect(copied).not.toContain(s);
    expect(q('[role="status"]', p2)?.textContent).toBe('Diagnostics copied to clipboard');
    vi.advanceTimersByTime(2100); flush(); expect(textOf(copyBtn())).toBe('Copy diagnostics');

    const toastErr = vi.spyOn(toast, 'error').mockImplementation(() => 0), err = new Error('Permission denied');
    writeText.mockRejectedValueOnce(err); copyBtn().click();
    await until(() => toastErr.mock.calls.length, 'toast');
    expect([toastErr.mock.calls[0], textOf(copyBtn()), q('[role="status"]', p2)?.textContent]).toEqual([[err, 'Could not copy diagnostics'], 'Copy diagnostics', 'Could not copy diagnostics']);

    toastErr.mockClear(); stubDescriptor(navigator, 'clipboard', { value: undefined, writable: true }); copyBtn().click();
    await until(() => toastErr.mock.calls.length, 'missing clipboard toast');
    expect(toastErr.mock.calls[0]![1]).toBe('Could not copy diagnostics');
  });
});

describe('Settings › Throughput', () => {
  const rowsOf = (root: HTMLElement) => qa('.tp-row', root).map(textOf);
  const cellsOf = (root: HTMLElement) => { const heads = qa('#throughput thead th', root).map((th) => th.textContent!.trim()); return qa('.tp-row', root).map((r) => Object.fromEntries(qa('td', r).map((td, i) => [heads[i], textOf(td)]))); };
  const tab = (root: HTMLElement, name: string) => qa<HTMLElement>('#throughput [role="radio"]', root).find((b) => b.textContent?.startsWith(name))!;
  const measureBtn = (root: HTMLElement) => qa<HTMLButtonElement>('button', root).find((b) => /Measure now|Measuring/.test(b.textContent ?? ''));
  async function mountBench(api = new MockApi('normal', 0), benchmark = true) {
    setupHub(api); const res = mountView(() => <Throughput benchmark={benchmark} />, { flush: false });
    await until(() => q('.tp-row', res.target), 'rows'); return { ...res, api };
  }

  it('renders desktop table and phone two-line list, switching Training/Inference and marking other adapters', async () => {
    const { target } = await mountBench();
    expect(qa('#throughput thead th', target).map((th) => th.textContent?.trim())).toEqual(['Device', 'Architecture', 'Image size', 'Batch', 'Precision', 'img/s', 'Range', 'Source', 'Updated']);
    expect([tab(target, 'Training').textContent, tab(target, 'Inference').textContent, rowsOf(target).length]).toEqual(['Training3', 'Inference2', 3]);
    expect(cellsOf(target)[0]).toMatchObject({ Device: 'GPU 0', Architecture: 'folo-n', 'Image size': '640 px', Batch: '16', Precision: 'f32', 'img/s': '212', Range: '205–220', Source: 'Measured · 99 samples' });
    expect(cellsOf(target)[0]!.Updated).toMatch(/^\d+m ago$/);
    click(tab(target, 'Inference'));
    expect([rowsOf(target).length, qa('#throughput thead th', target).map((th) => th.textContent?.trim()).includes('Latency')]).toEqual([2, true]);
    const other = qa<HTMLElement>('.tp-row', target).find((r) => r.textContent?.includes('RTX 3060'))!;
    expect([other.classList.contains('other'), /Measured on RTX 3060 · \d+ samples?( \(probes\))? · not used here/.test(other.textContent ?? ''), q('[title]', other)?.getAttribute('title')?.includes('Measured on another GPU (RTX 3060), so not used for this one')]).toEqual([true, true, true]);
    nextSub();

    setViewportWidth(390);
    const { target: tPh } = await mountBench();
    expect([q('#throughput table', tPh), rowsOf(tPh).length]).toEqual([null, 3]);
    expect(rowsOf(tPh)[0]).toMatch(/^folo-n 640 px · batch 16 · f32 99 samples · \d+m ago 212 img\/s 205–220$/);
    click(tab(tPh, 'Inference'));
    expect([rowsOf(tPh).length, rowsOf(tPh).find((r) => r.includes('RTX 3060'))?.includes('measured on another GPU')]).toEqual([2, true]);
  });

  it('handles on-demand probes, busy errors, feature gating, and stale epoch/connecting guards', async () => {
    const api1 = new MockApi('normal', 0), gate = deferred(), real = api1.benchmark.bind(api1);
    vi.spyOn(api1, 'benchmark').mockImplementation(async (b) => { await gate.promise; return real(b); });
    const { target: t1 } = await mountBench(api1);
    click(measureBtn(t1)!);
    expect([measureBtn(t1)!.getAttribute('aria-busy'), !!q('.tp-status[role="status"]', t1)]).toEqual(['true', true]);
    gate.resolve(); await until(() => rowsOf(t1).length === 4, 'probe row');
    expect([q('.tp-status', t1), tab(t1, 'Inference').textContent]).toEqual([null, 'Inference3']);
    expect(cellsOf(t1)[0]).toMatchObject({ Architecture: 'folo-n', 'Image size': '320 px', Batch: '16', Precision: 'f32', Source: 'Measured · 1 sample (a probe)' });
    nextSub();

    const api2 = new MockApi('normal', 0);
    await api2.createRun({ ...((await api2.runs())[0]!.config as TrainConfig), name: 'busy' });
    const { target: t2 } = await mountBench(api2); measureBtn(t2)!.click();
    const err = await until(() => q('.tp-status.err', t2), 'error');
    expect([err.getAttribute('role'), err.textContent?.includes('busy')]).toEqual(['alert', true]);
    nextSub();

    expect(measureBtn((await mountBench(new MockApi('normal', 0), false)).target)).toBeUndefined();
    nextSub();

    setupHub('no-throughput');
    const { target: t4 } = mountView(() => <Settings />, { flush: false });
    await until(() => q('#system .cap', t4), 'System panel'); expect(q('#throughput', t4)).toBeNull();
    nextSub();

    setupHub('normal');
    const { target: t5 } = mountView(() => <Settings />, { flush: false });
    await until(() => q('#throughput .tp-row', t5), 'Throughput panel');
    nextSub();

    const api6 = new MockApi('normal', 0), tpSpy = vi.spyOn(api6, 'throughput'), [g1, g2] = [deferred(), deferred()], real6 = api6.benchmark.bind(api6);
    const spy = vi.spyOn(api6, 'benchmark').mockImplementationOnce(async (b) => { await g1.promise; return real6(b); });
    const { target: t6 } = await mountBench(api6);
    click(measureBtn(t6)!); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBe('true');
    hub.epoch++; flush(); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBeNull();
    await tpSpy.mock.results.at(-1)!.value; flush();
    const tpAfterEpoch = tpSpy.mock.calls.length;
    g1.resolve(); await spy.mock.results[0]!.value; await new Promise((r) => setTimeout(r, 0)); flush();
    expect([tpSpy.mock.calls.length, toast.items]).toEqual([tpAfterEpoch, []]);

    spy.mockImplementationOnce(async (b) => { await g2.promise; return real6(b); });
    click(measureBtn(t6)!); expect(measureBtn(t6)!.getAttribute('aria-busy')).toBe('true');
    const tpBeforeConnect = tpSpy.mock.calls.length;
    hub.mode = 'connecting'; flush();
    expect([measureBtn(t6)!.disabled, measureBtn(t6)!.getAttribute('aria-busy')]).toEqual([true, null]);
    measureBtn(t6)!.click(); expect(spy).toHaveBeenCalledTimes(2);
    g2.resolve(); await spy.mock.results[1]!.value; await new Promise((r) => setTimeout(r, 0)); flush();
    expect([tpSpy.mock.calls.length, toast.items]).toEqual([tpBeforeConnect, []]);
  });
});

describe('Settings › Appearance', () => {
  const select = (root: HTMLElement, mode: 'dark' | 'light') => q<HTMLSelectElement>(`#appearance-${mode}`, root)!;
  const importFiles = async (root: HTMLElement, files: [string, string][]) => {
    const input = q<HTMLInputElement>('#appearance input[type="file"]', root)!;
    Object.defineProperty(input, 'files', { configurable: true, value: files.map(([name, body]) => new File([body], name, { type: 'application/json' })) });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    await until(() => q('#appearance .result', root)?.textContent?.includes(files[0]![0]), 'import results');
  };

  it('renders rows/options, handles mode/slot switching and missing custom id fallback, imports/replaces/removes themes with focus handoff', async () => {
    resetThemes();
    const { target } = mountView(() => <Appearance />);
    expect([
      qa('#appearance .s-name', target).map((n) => n.textContent),
      [...select(target, 'dark').options].map((o) => o.textContent), [...select(target, 'light').options].map((o) => o.value),
      q('#appearance', target)!.textContent?.includes('Used when the theme is Dark, or System while your system is dark.'),
      select(target, 'dark').getAttribute('aria-describedby'), q('label[for="appearance-light"]', target)?.textContent,
    ]).toEqual([['Theme', 'Dark theme', 'Light theme', 'Custom themes'], ['Dark', 'Midnight', 'Dim', 'High contrast dark'], ['light', 'paper', 'contrast-light'], true, 'appearance-dark-desc', 'Light theme']);

    chooseOpt(select(target, 'light'), 'paper');
    expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id, qa('[role="radio"]', target).map((r) => r.getAttribute('aria-checked'))]).toEqual(['light', 'paper', 'paper', ['false', 'true', 'false']]);
    prefs.theme = 'system'; flush(); chooseOpt(select(target, 'dark'), 'dim');
    expect([prefs.theme, prefs.darkTheme]).toEqual(['system', 'dim']);

    nextSub(); resetThemes();
    const { target: t2 } = mountView(() => <Appearance />);
    chooseOpt(select(t2, 'light'), 'light'); expect([prefs.theme, prefs.lightTheme, prefs.activeTheme.id]).toEqual(['dark', 'light', 'dark']);
    prefs.installThemes([parsed('n.json', night)]); prefs.useTheme('night'); flush();
    expect(select(t2, 'dark').value).toBe('night');
    prefs.removeTheme('night'); flush();
    expect([prefs.darkTheme, select(t2, 'dark').value]).toEqual(['night', 'dark']);
    prefs.theme = 'light'; flush(); chooseOpt(select(t2, 'dark'), 'dark');
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['light', 'night', 'light']);
    chooseOpt(select(t2, 'dark'), 'midnight');
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.id]).toEqual(['dark', 'midnight', 'midnight']);

    nextSub(); resetThemes();
    const { target: t3 } = mountView(() => <Appearance />);
    expect(q('#appearance .themes', t3)).toBeNull();
    await importFiles(t3, [['night.json', themeJson()], ['typo.json', themeJson({ id: 'typo', color: { bg: { ap: '#000000' } } })], ['notes.txt', 'hello']]);
    const badJsonMsg = (() => { try { JSON.parse('hello'); return ''; } catch (e) { return (e as Error).message; } })();
    expect(qa('#appearance .result', t3).map((r) => [r.textContent, r.classList.contains('bad')])).toEqual([
      ['Installed Night (night.json)', false], ['typo.json: color.bg.ap: not a colour token', true], [`notes.txt: not valid JSON (${badJsonMsg})`, true],
    ]);
    const item = q('#appearance .themes li', t3)!;
    expect([q('.t-name', item)?.textContent, item.textContent?.includes('based on Midnight'), [...select(t3, 'dark').options].map((o) => o.value), select(t3, 'dark').querySelector('optgroup')?.label]).toEqual(['Night', true, ['dark', 'midnight', 'dim', 'contrast-dark', 'night'], 'Custom']);
    await importFiles(t3, [['night-2.json', themeJson({ name: 'Night two' })]]);
    expect(q('#appearance .result', t3)?.textContent).toBe('Replaced Night two (night-2.json)');
    click(q<HTMLButtonElement>('#appearance button[aria-label="Remove Night two"]', t3)!);
    expect([prefs.customThemes, q('#appearance .themes', t3)]).toEqual([[], null]);

    await importFiles(t3, [['zulu.json', themeJson({ id: 'zulu', name: 'Zulu' })]]);
    await importFiles(t3, [['amber.json', themeJson({ id: 'amber', name: 'Amber', mode: 'light', base: 'paper' })]]);
    expect(qa('#appearance .themes .t-name', t3).map((n) => n.textContent)).toEqual(['Amber', 'Zulu']);
    const removeAmber = q<HTMLButtonElement>('#appearance button[aria-label="Remove Amber"]', t3)!;
    removeAmber.focus(); click(removeAmber); await Promise.resolve();
    expect(document.activeElement).toBe(q<HTMLButtonElement>('#appearance button[aria-label="Remove Zulu"]', t3));
    click(document.activeElement as HTMLButtonElement); await Promise.resolve();
    expect(document.activeElement?.textContent?.trim()).toBe('Import theme…');
  });

  it('handles overflow readout (#382), install/quota errors, and document.fonts listener cleanup', async () => {
    const long = 'Night shift with the long name', desc = (r: HTMLElement) => q('#appearance-dark-desc', r)!;
    let perChar = 10;
    const setupOverflow = (charWidth: number) => {
      resetThemes(); perChar = charWidth;
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: (t: string) => ({ width: t.length * perChar }) } as unknown as CanvasRenderingContext2D);
      vi.spyOn(HTMLSelectElement.prototype, 'clientWidth', 'get').mockReturnValue(100);
      vi.stubGlobal('ResizeObserver', class { constructor(private cb: () => void) {} observe() { this.cb(); } disconnect() {} });
      prefs.installThemes([parsed('n.json', { ...night, name: long }), parsed('s.json', { ...night, id: 'short', name: 'Short' })]);
      prefs.useTheme('night');
    };
    setupOverflow(10);
    const { target: t1 } = mountView(() => <Appearance />);
    expect([q('.whole', desc(t1))?.textContent, select(t1, 'dark').getAttribute('aria-describedby')]).toEqual([`Chosen: ${long}`, 'appearance-dark-desc']);
    chooseOpt(select(t1, 'dark'), 'short');
    expect([q('.whole', desc(t1)), desc(t1).textContent]).toEqual([null, 'Used when the theme is Dark, or System while your system is dark.']);
    nextSub();

    setupOverflow(2);
    const fonts = new EventTarget(); stubDescriptor(document, 'fonts', { value: fonts, writable: true });
    const { target: t2 } = mountView(() => <Appearance />);
    expect(q('.whole', desc(t2))).toBeNull();
    perChar = 10; fonts.dispatchEvent(new Event('loadingdone')); flush();
    expect(q('.whole', desc(t2))?.textContent).toBe(`Chosen: ${long}`);
    nextSub(); resetThemes();

    vi.spyOn(prefs, 'installThemes').mockImplementationOnce(() => { throw new Error('boom'); });
    const { target: t3 } = mountView(() => <Appearance />);
    await importFiles(t3, [['night.json', themeJson()]]);
    expect(q('#appearance .result', t3)?.textContent).toBe("night.json: couldn't import (boom)");
    await importFiles(t3, [['dusk.json', themeJson({ id: 'dusk', name: 'Dusk' })]]);
    expect(q('#appearance .result', t3)?.textContent).toBe('Installed Dusk (dusk.json)');

    nextSub(); resetThemes();
    let refuse = true; const real = localStorage;
    vi.stubGlobal('localStorage', { getItem: (k: string) => real.getItem(k), setItem: (k: string, v: string) => { if (refuse && k === 'folo.themes') throw new DOMException('full', 'QuotaExceededError'); real.setItem(k, v); }, removeItem: (k: string) => real.removeItem(k), clear: () => real.clear(), key: (i: number) => real.key(i), get length() { return real.length; } });
    const { target: t4 } = mountView(() => <Appearance />);
    expect(q('#appearance .unsaved', t4)).toBeNull();
    await importFiles(t4, [['night.json', themeJson()]]);
    expect([q('#appearance .unsaved', t4)?.textContent, qa('#appearance .themes .t-name', t4).map((n) => n.textContent)]).toEqual(["Couldn't save to this browser's storage; your custom themes last until you close this tab.", ['Night']]);
    chooseOpt(select(t4, 'dark'), 'night'); expect(prefs.activeTheme.id).toBe('night');
    refuse = false; await importFiles(t4, [['dusk2.json', themeJson({ id: 'dusk2', name: 'Dusk 2' })]]);
    expect(q('#appearance .unsaved', t4)).toBeNull();
    nextSub(); resetThemes();

    const active = new Set<EventListenerOrEventListenerObject>();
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
    const res = openCloud(api);
    await until(() => { const b = findByText(res.target, 'Connect'); return b && !b.disabled ? b : null; }, 'Connect');
    btn(res.target, 'Connect').click();
    return { ...res, d: (await until(() => openDlg()?.querySelector('input') && openDlg(), 'connect dialog'))! };
  };

  it('lists connections/instances, empty state, trouble alerts, and per-row Check busy state', async () => {
    const { target: t1 } = openCloud(new MockApi('normal', 0));
    const li = (await until(() => q('.cx-row .cx-name', t1), 'connection')).closest('li')!;
    expect([textOf(q('.cx-name', li)), qa('.cx-meta .ui-meta > span', li).map(textOf), Boolean(findByText(li, 'Check') && findByText(li, 'Disconnect'))]).toEqual(['RunPod', ['you@example.com', 'Balance $42.17', 'checked 3m ago'], true]);
    const inst = await until(() => q('table.inst tbody tr', t1), 'instances');
    expect([inst.classList.contains('ended'), textOf(q('.run a', inst)), textOf(q('.st', inst)), findByText(inst, 'Terminate')]).toEqual([true, 'shapes-m', 'Terminated', undefined]);
    nextSub();

    const { target: t2 } = openCloud(new MockApi('cloud-none', 0));
    await until(() => textOf(q('#cloud', t2)).includes('No cloud connected'), 'empty state');
    expect([qa('#cloud button', t2).filter((b) => textOf(b) === 'Connect').length, q('#cloud-instances', t2)]).toEqual([1, null]);
    nextSub();

    const { target: t3 } = openCloud(new MockApi('cloud-trouble', 0));
    const err = await until(() => q('.cx-error', t3), 'error');
    expect([textOf(err).includes('RunPod rejected this API key'), !!findByText(err.closest('li')!, 'Check again')]).toEqual([true, true]);
    const callout = await until(() => q('#cloud-instances .callout', t3), 'callout'), tr = q('table.inst tbody tr', t3)!;
    expect([callout.getAttribute('role'), qa('.ident', callout).map(textOf), textOf(q('.st', tr)), !!findByText(tr, 'Terminate')]).toEqual(['alert', ['folo-run_c3d5-4c1a', 'k2x9wq7m3fz1'], 'Terminating', true]);
    nextSub();

    const api4 = new MockApi('normal', 0), gate = deferred(), realCheck = api4.checkCloudConnection.bind(api4);
    vi.spyOn(api4, 'checkCloudConnection').mockImplementation(async (id) => { await gate.promise; return { ...(await realCheck(id)), balance_usd: 40.5 }; });
    const { target: t4 } = openCloud(api4), li4 = (await until(() => q('.cx-row .cx-name', t4), 'connection')).closest('li')!;
    click(btn(li4, 'Check')); expect(btn(li4, 'Check').getAttribute('aria-busy')).toBe('true');
    gate.resolve(); await until(() => textOf(li4).includes('Balance $40.50'), 'refreshed row');
    nextSub();

    const api5 = new MockApi('normal', 0), first = (await api5.cloudConnections())[0]!, second = { ...first, id: 'cc_second', name: 'Remote Box', provider: 'remote' };
    api5.cloudConnections = async () => [first, second];
    const gates = new Map<string, () => void>();
    vi.spyOn(api5, 'checkCloudConnection').mockImplementation((id) => new Promise((ok) => gates.set(id, () => ok(id === first.id ? { ...first, balance_usd: 11 } : { ...second, balance_usd: 22 }))));
    const { target: t5 } = openCloud(api5);
    await until(() => qa('.cx-row .cx-name', t5).length === 2, 'two connections');
    const [btnA, btnB] = qa<HTMLElement>('.cx-row', t5).map((r) => btn(r, 'Check'));
    click(btnA!); click(btnB!); expect([btnA!.getAttribute('aria-busy'), btnB!.getAttribute('aria-busy')]).toEqual(['true', 'true']);
    gates.get(first.id)!(); await until(() => btnA!.getAttribute('aria-busy') !== 'true', 'first finished');
    expect(btnB!.getAttribute('aria-busy')).toBe('true');
    gates.get(second.id)!(); await until(() => btnB!.getAttribute('aria-busy') !== 'true', 'second finished');
  });

  it('validates/submits ConnectDialog with strict secret isolation, provider switching, and empty/invalid token/URL messages', async () => {
    const { d: d1 } = await openConnect(), key = q<HTMLInputElement>('input[type="password"]', d1)!;
    await until(() => document.activeElement === key, 'focus on key');
    expect(qa('label', d1).map(textOf)).toEqual(expect.arrayContaining(['API key', 'Worker download URL Optional']));
    key.blur(); await submitForm(d1);
    await until(() => textOf(q('.msg.error', d1)) === 'Enter the API key.', 'required message');
    await until(() => document.activeElement === key, 'focus on errored field');
    expect(key.getAttribute('autocomplete')).toBe('off');
    typeIn(key, 'rpa_bad_SECRET_0042'); await submitForm(d1);
    const msg = await until(() => q(`#${key.id}-error`, d1), 'field error');
    expect([textOf(msg), key.getAttribute('aria-invalid'), toast.items, document.body.textContent?.includes('SECRET_0042'), JSON.stringify(localStorage).includes('SECRET_0042')]).toEqual(['RunPod rejected this key.', 'true', [], false, false]);
    nextSub();

    const { target: t2, d: d2 } = await openConnect();
    typeIn(q<HTMLInputElement>('input[type="password"]', d2)!, 'rpa_live_key_7f3a'); await submitForm(d2);
    await until(() => toast.items.length, 'toast');
    expect([toast.items[0], openDlg()]).toEqual([expect.objectContaining({ tone: 'success', title: 'Connected RunPod' }), null]);
    await until(() => cxNames(t2).includes('RunPod 2'), 'new row');
    expect(document.body.textContent).not.toContain('rpa_live_key_7f3a');
    nextSub();

    const { d: d3 } = await openConnect();
    typeIn(q<HTMLInputElement>('input[type="password"]', d3)!, 'rpa_typed_first');
    pickRadio(d3, 'Remote FOLO server');
    expect(qa('label', d3).map(textOf)).toEqual(expect.arrayContaining(['Server URL', 'Token Optional', 'Name Optional']));
    pickRadio(d3, 'RunPod'); expect(q<HTMLInputElement>('input[type="password"]', d3)!.value).toBe('');
    nextSub();

    const api4 = new MockApi('normal', 0);
    vi.spyOn(api4, 'connectCloud').mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 needs a token (it runs with `--token`)'));
    const { d: d4 } = await openConnect(api4);
    pickRadio(d4, 'Remote FOLO server'); typeIn(q<HTMLInputElement>('input[type="text"]', d4)!, 'http://10.0.0.5:7878');
    const tok = q<HTMLInputElement>('input[type="password"]', d4)!;
    await submitForm(d4);
    expect(textOf(await until(() => q(`#${tok.id}-error`, d4), 'field error'))).toBe('The server at 10.0.0.5 needs a token (it runs with --token).');
    vi.mocked(api4.connectCloud).mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 rejected the token'));
    typeIn(tok, 'wrong'); await submitForm(d4);
    await until(() => textOf(q(`#${tok.id}-error`, d4)) === 'Remote FOLO server rejected this token.', 'rejection');
    nextSub();

    const { target: t5, d: d5 } = await openConnect(new MockApi('cloud-none', 0));
    pickRadio(d5, 'Remote FOLO server');
    const urlInput = q<HTMLInputElement>('input[type="text"]', d5)!;
    typeIn(urlInput, 'http://127.0.0.1:99999'); await submitForm(d5);
    const err5 = await until(() => q(`#${urlInput.id}-error`, d5), 'URL error');
    expect([openDlg() === d5, textOf(err5), urlInput.getAttribute('aria-invalid'), cxNames(t5).length]).toEqual([true, 'The server URL is not a valid URL.', 'true', 0]);
  });

  it('confirms Disconnect/Terminate, frames retry termination, and deduplicates stacked provider/connection errors', async () => {
    const { target: t1 } = openCloud(new MockApi('cloud-training', 0));
    const li = (await until(() => q('.cx-row .cx-name', t1), 'connection')).closest('li')!;
    btn(li, 'Disconnect').click();
    const d1 = (await until(openDlg, 'dialog'))!; clickFooter(d1, 'Disconnect');
    expect(textOf(await until(() => q('[role="alert"] [data-notice]', d1), 'refusal'))).toContain('RunPod has a live instance, folo-run_c7b1-9d03');
    expect(toast.items).toEqual([]); clickFooter(d1, 'Cancel');

    const row = await until(() => qa('table.inst tbody tr', t1).find((r) => findByText(r, 'Terminate')), 'live instance');
    expect([textOf(q('.st', row)), textOf(row).includes('stop request at')]).toEqual(['Running', true]);
    btn(row, 'Terminate').click();
    const d2 = (await until(openDlg, 'dialog'))!, desc = textOf(q('header p', d2));
    expect([desc.includes('fasteners-l'), desc.includes('Billing continues until RunPod confirms it is stopped'), desc.includes('is shut down now')]).toEqual([true, true, false]);
    await until(() => document.activeElement?.hasAttribute('data-safe'), 'safe button focused');
    clickFooter(d2, 'Terminate'); await until(() => toast.items.length, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'info', title: 'Terminating the RTX 4090' });
    await until(() => textOf(q('table.inst tbody tr .st', t1)) === 'Terminating', 'new state');
    nextSub();

    const { target: t3 } = openCloud(new MockApi('cloud-trouble', 0)), r3 = await until(() => q('table.inst tbody tr', t3), 'unconfirmed instance');
    expect(textOf(q('.st', r3))).toBe('Terminating');
    btn(r3, 'Terminate').click();
    const d3 = (await until(openDlg, 'retry terminate dialog'))!, desc3 = textOf(q('header p', d3));
    expect([textOf(q('header h2', d3)), desc3.includes('asks RunPod again to terminate the RTX 4090'), desc3.includes('Billing may continue until RunPod confirms it is stopped'), desc3.includes('is shut down now'), !!findByText(q('footer', d3)!, 'Cancel')]).toEqual(['Retry termination?', true, true, false, true]);
    nextSub();

    const api4 = new MockApi('normal', 0), realProv = api4.cloudProviders.bind(api4); let fail = true;
    api4.cloudProviders = () => (fail ? Promise.reject(new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no list of providers).')) : realProv());
    api4.cloudConnections = async () => [];
    const { target: t4 } = openCloud(api4);
    const err4 = await until(() => qa('.state', t4).find((e) => textOf(e).includes('Could not load the cloud providers')), 'error');
    expect([textOf(err4).includes('unexpected shape'), btn(t4, 'Connect').disabled]).toEqual([true, true]);
    fail = false; btn(err4, 'Retry').click();
    await until(() => !textOf(t4).includes('Could not load the cloud providers') && !btn(t4, 'Connect').disabled, 'recovered');
    nextSub();

    const api5 = new MockApi('normal', 0), [rp5, rc5] = [api5.cloudProviders.bind(api5), api5.cloudConnections.bind(api5)]; let fail5 = true;
    api5.cloudProviders = () => (fail5 ? Promise.reject(new ApiError(503, 'offline', 'server down')) : rp5());
    api5.cloudConnections = () => (fail5 ? Promise.reject(new ApiError(503, 'offline', 'server down')) : rc5());
    const { target: t5 } = openCloud(api5);
    const err5 = await until(() => qa('.state', t5).find((e) => textOf(e).includes('Could not load cloud settings')), 'cloud error');
    expect(qa('#cloud .state', t5)).toHaveLength(1);
    fail5 = false; btn(err5, 'Retry').click();
    await until(() => cxNames(t5).length > 0, 'connections loaded'); expect(q('#cloud .state', t5)).toBeNull();
  });

  it('isolates in-flight Connect/Disconnect/Terminate sessions, hub reconnects, and polling/rAF cleanup (#309)', async () => {
    const api1 = new MockApi('normal', 0), gRej = deferred<never>();
    vi.spyOn(api1, 'connectCloud').mockImplementation(() => gRej.promise);
    const { d: d1 } = await openConnect(api1);
    typeIn(q<HTMLInputElement>('input[type="password"]', d1)!, 'rpa_in_flight'); await submitForm(d1);
    pickRadio(d1, 'Remote FOLO server'); gRej.reject(new ApiError(422, 'cloud_auth_failed', 'bad runpod key')); await flushMicro(2);
    expect([q('.msg.error', d1), q('.err', d1)]).toEqual([null, null]);
    nextSub();

    const api2 = new MockApi('normal', 0), real2 = api2.connectCloud.bind(api2), gOk = deferred();
    vi.spyOn(api2, 'connectCloud').mockImplementation(async (req) => { await gOk.promise; return real2(req); });
    const { target: t2, d: d2 } = await openConnect(api2);
    typeIn(q<HTMLInputElement>('input[type="password"]', d2)!, 'rpa_deferred_ok'); await submitForm(d2);
    pickRadio(d2, 'Remote FOLO server');
    const urlInput = q<HTMLInputElement>('input[type="text"]', d2)!; typeIn(urlInput, 'http://10.0.0.9:7878');
    gOk.resolve(); await until(() => cxNames(t2).includes('RunPod 2'), 'committed row');
    expect([toast.items[0], openDlg() === d2, urlInput.value]).toEqual([expect.objectContaining({ tone: 'success', title: 'Connected RunPod' }), true, 'http://10.0.0.9:7878']);
    nextSub();

    const api3 = new MockApi('normal', 0), base = (await api3.cloudConnections())[0]!;
    const [connB, connC] = [{ ...base, id: 'cc_b', name: 'Server B', provider: 'remote' }, { ...base, id: 'cc_c', name: 'Server C', provider: 'remote' }];
    api3.cloudConnections = async () => [base, connB, connC];
    const discGates = new Map<string, ReturnType<typeof deferred<void>>>();
    vi.spyOn(api3, 'disconnectCloud').mockImplementation((id) => { const g = deferred(); discGates.set(id, g); return g.promise; });
    const inst0 = (await api3.cloudInstances())[0]!, [instA, instB] = [{ ...inst0, id: 'ci_a', name: 'pod-a', status: 'running' as const }, { ...inst0, id: 'ci_b', name: 'pod-b', status: 'running' as const }];
    api3.cloudInstances = async () => [instA, instB];
    const termGates = new Map<string, ReturnType<typeof deferred<typeof instA>>>();
    vi.spyOn(api3, 'terminateCloudInstance').mockImplementation((id) => { const g = deferred<typeof instA>(); termGates.set(id, g); return g.promise; });
    const { target: t3 } = openCloud(api3);
    await until(() => qa('.cx-row .cx-name', t3).length === 3, 'three connections');
    const cxRows = () => qa<HTMLElement>('.cx-row', t3);
    const startAndDismiss = async (row: HTMLElement, action: string, cancel: string) => { btn(row, action).click(); const dlg = (await until(openDlg, `${action} dialog`))!; clickFooter(dlg, action); clickFooter(dlg, cancel); };
    await startAndDismiss(cxRows()[0]!, 'Disconnect', 'Cancel');
    btn(cxRows()[1]!, 'Disconnect').click();
    let d3 = (await until(openDlg, 'disconnect B'))!; expect(textOf(q('header', d3))).toContain('Disconnect Server B?');
    discGates.get(base.id)!.resolve(); await until(() => !cxNames(t3).includes('RunPod'), 'RunPod removed');
    expect([openDlg() === d3, textOf(q('header', d3)).includes('Disconnect Server B?')]).toEqual([true, true]);
    clickFooter(d3, 'Disconnect'); clickFooter(d3, 'Cancel');
    btn(cxRows().find((r) => textOf(r).includes('Server C'))!, 'Disconnect').click();
    d3 = (await until(openDlg, 'disconnect C'))!;
    discGates.get(connB.id)!.reject(new ApiError(409, 'connection_in_use', 'Server B busy')); await flushMicro(2);
    expect([q('[role="alert"] [data-notice]', d3), toast.items.some((t) => t.tone === 'error' && t.title === 'Could not disconnect Server B')]).toEqual([null, true]);
    clickFooter(d3, 'Cancel');

    await until(() => qa('table.inst tbody tr', t3).length === 2, 'two live instances');
    const instRows = () => qa<HTMLElement>('table.inst tbody tr', t3);
    await startAndDismiss(instRows()[0]!, 'Terminate', 'Keep it running');
    btn(instRows()[1]!, 'Terminate').click();
    d3 = (await until(openDlg, 'terminate B'))!;
    termGates.get(instA.id)!.resolve({ ...instA, status: 'terminating' as unknown as 'running' });
    await until(() => textOf(q('.st', instRows()[0]!)) === 'Terminating', 'inst A terminating');
    expect(openDlg()).toBe(d3);
    nextSub();

    const api4 = new MockApi('cloud-training', 0), live = (await api4.cloudInstances())[0]!, g4 = deferred<typeof live>();
    vi.spyOn(api4, 'terminateCloudInstance').mockImplementation(() => g4.promise);
    const { target: t4 } = openCloud(api4), row4 = await until(() => qa('table.inst tbody tr', t4).find((r) => findByText(r, 'Terminate')), 'live instance');
    btn(row4, 'Terminate').click(); clickFooter((await until(openDlg, 'terminate dialog'))!, 'Terminate');
    hub.mode = 'connecting'; flush();
    expect([openDlg(), btn(t4, 'Connect').disabled, btn(t4, 'Check').disabled, btn(t4, 'Disconnect').disabled, btn(row4, 'Terminate').disabled]).toEqual([null, true, true, true, true]);
    g4.resolve({ ...live, status: 'terminating' }); await flushMicro(2);
    expect([toast.items, textOf(q('.st', row4))]).toEqual([[], 'Running']);
    hub.mode = 'mock'; flush(); btn(t4, 'Connect').click(); await until(openDlg, 'connect dialog');
    hub.epoch++; flush(); expect(openDlg()).toBeNull();
    nextSub();

    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const api5 = new MockApi('cloud-training', 0), runsSpy = vi.spyOn(api5, 'runs');
    setupHub(api5); mountRoot(() => { watched.source = new Resource((s) => hub.api.runs(s)); }); flush();
    await until(() => watched.source?.data, 'watched.source'); expect(runsSpy).toHaveBeenCalledTimes(1);
    const pollGate = deferred(), realInst = api5.cloudInstances.bind(api5); let instCalls = 0;
    const instSpy = vi.spyOn(api5, 'cloudInstances').mockImplementation(async () => (++instCalls === 2 && (await pollGate.promise), realInst()));
    const { target: t5, unmount } = openCloud(api5);
    await until(() => q('table.inst tbody tr', t5), 'live instance');
    expect([runsSpy.mock.calls.length, instSpy.mock.calls.length]).toEqual([1, 1]);
    hub.mode = 'connecting'; flush(); vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(1);
    hub.mode = 'mock'; flush(); vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(2);
    vi.advanceTimersByTime(5000); expect(instSpy).toHaveBeenCalledTimes(2);
    pollGate.resolve(); await Promise.resolve();
    const cancelRaf = vi.spyOn(globalThis, 'cancelAnimationFrame');
    click(btn(q('table.inst tbody tr', t5)!, 'Terminate')); unmount();
    expect(cancelRaf).toHaveBeenCalled();
  });
});
