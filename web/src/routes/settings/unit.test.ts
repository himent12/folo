// @vitest-environment happy-dom
// Pure unit tests for Settings: scroll-spy, capabilities/SIMD, diagnostics sanitization/report, server URL/fieldMessage, and theme import/commands.
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { Capabilities, CloudField, CpuSimd, Gpu } from '$lib/api/types';
import { parseThemeFile, THEME_FILE_MAX, type ParsedFile } from '$lib/design/themes';
import { prefs } from '$lib/prefs';
import { rank } from '$lib/shell/commandPalette/scoring';
import { themeCommands } from '$lib/shell/themeCommands';
import { saveRouteState, teardownRoute } from '../routeTestHarness.testing';
import { importPicked, readPicked, resultText } from './Appearance';
import {
  capabilityRows, densityLabel, deviceSummary, formatDiagnosticsReport, formatPing, isSystemInfo,
  mergeFeatures, resolveDeviceLabel, safePingError, sanitizeServerUrl,
} from './capabilities';
import { fieldMessage } from './Cloud';
import { addressProblem, serverAddress } from './ConnectionPanel';
import { sectionAt } from './spy';

beforeEach(saveRouteState);
afterEach(teardownRoute);

const gpu: Gpu = { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 0, util: null };
const on: Capabilities = { device: 'gpu:0', shader_f16: true, tensor_cores: { available: true, enabled: true, reason: null }, amp: { available: true, reason: null } };
const offReason = 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)';
const simd = (over: Partial<CpuSimd> = {}): CpuSimd => ({ avx2: false, avx_vnni: false, avx512_vnni: false, neon: false, int8_fast: false, int8_kernel: 'portable', ...over });

const night = { folo_theme: 1, id: 'night', name: 'Night', mode: 'dark', base: 'midnight' };
const themeJson = (over: Record<string, unknown> = {}) => JSON.stringify({ ...night, ...over });
const parsed = (name: string, v: unknown): ParsedFile => ({ file: name, ...parseThemeFile(JSON.stringify(v)) });

describe('settings scroll-spy and capabilityRows', () => {
  it('picks the last section at or above the chrome line without snapping on bottom-out', () => {
    const page = (scroll: number) => [{ id: 'connection', top: 120 }, { id: 'appearance', top: 600 }, { id: 'system', top: 2400 }, { id: 'about', top: 4000 }].map((s) => ({ ...s, top: s.top - scroll }));
    expect([sectionAt(page(0), 120), sectionAt(page(500), 120), sectionAt(page(2400), 120), sectionAt([], 120)]).toEqual(['connection', 'appearance', 'system', undefined]);
  });

  it('formats capabilityRows across GPU/Dx12/Metal/CPU, self-test failures, deviceSummary, and CPU int8 SIMD tiers', () => {
    const allOn = capabilityRows(on);
    expect(allOn.map((r) => [r.id, r.state, r.word])).toEqual([['f16', 'on', 'Available'], ['tensor_cores', 'on', 'On'], ['amp', 'on', 'Available']]);
    expect(allOn.every((r) => r.raw === null && r.fix === null)).toBe(true);

    const [, tc, amp] = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: offReason }, amp: { available: false, reason: `mixed-precision training (amp) needs ...: gpu:0 has tensor cores ${offReason}` } });
    expect(tc).toMatchObject({ state: 'off', word: 'Off', raw: offReason, fix: { say: 'Restart the server with them on:', command: 'folo serve --tensor-cores' } });
    expect(amp).toMatchObject({ state: 'none', word: 'Not available', fix: null });
    expect([amp!.note.includes('See the command under Tensor cores.'), amp!.raw?.includes('mixed-precision')]).toEqual([true, true]);

    const none = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: RTX (Dx12) has no cooperative matrices in wgpu' }, amp: { available: false, reason: 'x' } });
    expect(none[1]).toMatchObject({ state: 'none', word: 'Not available', fix: { say: 'Restart the server on Vulkan to use them.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores" } });
    expect([none[2]!.note.includes('See the command under Tensor cores.'), none[2]!.fix]).toEqual([true, null]);

    const metal = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: no cooperative matrices' }, amp: { available: false, reason: 'x' } }, [{ ...gpu, backend: 'metal' }]);
    expect([metal[1]!.fix, metal[2]!.fix, metal[2]!.note.includes('See the command')]).toEqual([null, null, false]);
    expect(capabilityRows({ ...on, shader_f16: false }, [{ ...gpu, backend: 'dx12' }])[0]!.fix).toEqual({ say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve" });
    expect(capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: 'off: something new' } })[1]!.note).toBe('Off: something new.');

    const cpuRows = capabilityRows({ device: 'cpu', shader_f16: false, tensor_cores: { available: false, enabled: false, reason: 'off: no GPU' }, amp: { available: false, reason: 'needs a GPU' } });
    expect(cpuRows[0]).toMatchObject({ state: 'none', fix: null });
    expect([cpuRows[1]!.note, cpuRows[2]!.note]).toEqual([expect.stringMatching(/CPU/), expect.stringMatching(/trains on the CPU/)]);
    expect([deviceSummary(on, [gpu], 'Ryzen'), deviceSummary({ device: 'cpu' }, [gpu], 'AMD Ryzen 9'), deviceSummary({ device: 'gpu:3' }, [gpu], '')]).toEqual(['NVIDIA GeForce RTX 4080 SUPER · Vulkan', 'AMD Ryzen 9', 'gpu:3']);

    const reason = 'off: the tensor-core self-test failed (results differ from the standard kernels)';
    const st = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason }, amp: { available: false, reason: `mixed-precision training (amp) needs a GPU with tensor cores: gpu:0 has tensor cores ${reason}` } });
    expect(st[1]!.fix).toEqual({ say: 'To see why, run:', command: 'folo doctor --tensor-cores' });
    expect([st[2]!.fix, st[2]!.note.includes('self-test failed'), st[2]!.note.includes('See the command under Tensor cores.')]).toEqual([null, true, true]);

    const cases: [Partial<CpuSimd>, 'on' | 'none', string, string, boolean][] = [
      [{ avx2: true, avx_vnni: true, avx512_vnni: true, int8_fast: true, int8_kernel: 'AVX-512 VNNI (512-bit)' }, 'on', 'AVX-512 VNNI (512-bit)', 'AVX-512 VNNI, AVX-VNNI, AVX2', false],
      [{ avx2: true, int8_kernel: 'AVX2' }, 'on', 'AVX2', 'without hardware VNNI (AVX2)', false],
      [{}, 'none', 'portable', 'portable scalar kernel', false],
      [{ avx2: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: AVX2)', true],
      [{ neon: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: NEON)', true],
    ];
    for (const [over, state, word, noteSub, forbidSimd] of cases) {
      const row = capabilityRows(on, [gpu], simd(over))[3]!;
      expect(row).toMatchObject({ id: 'cpu_simd', label: 'CPU int8 SIMD', state, word });
      expect(row.note).toContain(noteSub);
      if (forbidSimd) expect(row.note).not.toMatch(/SIMD accelerates/i);
    }
  });
});

describe('diagnostics, serverAddress, and fieldMessage helpers', () => {
  it('sanitizes URLs, validates SystemInfo, classifies ping errors, and formats sanitized reports', () => {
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
      isSystemInfo({ status: 'ok' }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: 'yes' } }),
      isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: true, avx_vnni: true, avx512_vnni: false, neon: false, int8_fast: true, int8_kernel: 'AVX-VNNI' } }),
      isSystemInfo(null),
    ]).toEqual([false, false, false, true, false]);
    expect(resolveDeviceLabel({ status: 'ok' } as never)).toEqual({ id: '—', summary: 'Not loaded' });
    expect([
      safePingError(new ApiError(0, 'network', 'Failed to fetch', null, 'GET /api/system')),
      safePingError(new ApiError(503, 'unavailable', 'secret path C:/Users/alice/data https://u:p@h/?t=1', null, 'GET /api/system')),
      safePingError(new DOMException('timeout', 'TimeoutError')),
      safePingError(new Error('Invalid /api/system response')),
      safePingError(new Error('raw internal stack')),
    ]).toEqual(['Unreachable', 'HTTP 503', 'Timed out', 'Invalid response', 'Unreachable']);

    expect([formatPing(null), formatPing(0.3), formatPing(14.6), formatPing(null, 'HTTP 503')]).toEqual(['Not measured', '<1 ms', '15 ms', 'Failed (HTTP 503)']);
    expect([densityLabel('s'), densityLabel('m'), densityLabel('l')]).toEqual(['Compact (S)', 'Medium (M)', 'Large (L)']);
    expect(mergeFeatures(['throughput', 'cloud', 'https://u:p@host/?t=1'], ['cloud', 'benchmark', '  '])).toEqual(['benchmark', 'cloud', 'throughput']);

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
  });

  it('normalizes/validates serverAddress, addressProblem, and fieldMessage', () => {
    expect([serverAddress(' localhost:7915/ '), serverAddress('127.0.0.1:7915'), serverAddress('https://folo.example.com'), serverAddress('')]).toEqual(['http://localhost:7915', 'http://127.0.0.1:7915', 'https://folo.example.com', '']);
    for (const ok of ['localhost:7915', '', '[::1]:7878', 'https://folo.example.com/studio', 'https://folo.example.com/@team']) expect(addressProblem(serverAddress(ok)), ok).toBeNull();
    expect([addressProblem(serverAddress('ftp://x')), addressProblem(serverAddress('ftp://'))]).toEqual(['The server URL must start with http:// or https://.', 'The server URL must start with http:// or https://.']);
    for (const bad of [
      'http://a b', 'http://:7878', 'http://', 'http:///studio', '/studio', 'https:/localhost:7878', 'http://localhost:',
      'http://[::1]:', 'http://127.0.0.1:7878\\', 'http://127.0.0.1:7878\\api', 'http://@localhost', 'http://:@localhost',
      'http://localhost:99999', 'http://localhost:abc', 'http://localhost:0', 'http://[::1', 'http://127.0.0.1:7878?foo=1',
      'http://127.0.0.1:7878?', 'http://127.0.0.1:7878#section', 'http://user:pass@127.0.0.1:7878', 'javascript:alert(1)',
    ]) expect(addressProblem(serverAddress(bad)), bad).toBe('Use a full address like http://127.0.0.1:7878.');

    expect(fieldMessage({ key: 'url', label: 'Server URL' } as CloudField, '`url` must start with https:// or http://')).toBe('The server URL must start with https:// or http://.');
    expect(fieldMessage({ key: 'worker_base_url', label: 'Worker download URL' } as CloudField, '`worker_base_url` has no host')).toBe('The worker download URL has no host.');
  });
});

describe('theme file streaming, serialization, and palette themeCommands', () => {
  it('refuses oversized files unread, serializes concurrent picks, isolates malformed files, and exposes themeCommands', async () => {
    const log: string[] = [];
    const file = (name: string, size: number, body: string, gate?: Promise<void>) =>
      ({
        name, size,
        arrayBuffer: async () => {
          if (size > THEME_FILE_MAX) throw new Error('a refused file was read');
          log.push(`read ${name}`);
          await gate;
          return new TextEncoder().encode(body).buffer;
        },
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

    for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id);
    log.length = 0;
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const one = importPicked([file('first.json', 10, themeJson({ name: 'First' }), gate)]);
    const two = importPicked([file('second.json', 10, themeJson({ name: 'Second' }))]);
    await new Promise((r) => setTimeout(r, 10));
    expect([log, prefs.customThemes.length]).toEqual([['read first.json'], 0]);
    release();
    expect([(await one).map(resultText), (await two).map(resultText), prefs.customThemes.map((t) => t.name)]).toEqual([['Installed First (first.json)'], ['Replaced Second (second.json)'], ['Second']]);

    for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id);
    const n = 400_000;
    const deep = `{"folo_theme": 1, "id": "deep", "name": "Deep", "mode": "dark", "$c": ${'['.repeat(n)}${']'.repeat(n)}}`;
    const gone = { name: 'gone.json', get size(): number { throw new Error('gone'); }, arrayBuffer: () => Promise.reject(new Error('never read')) } as unknown as File;
    const res = await importPicked([file('a.json', 10, themeJson()), file('deep.json', deep.length, deep), gone, file('b.json', 10, themeJson({ id: 'dusk', name: 'Dusk' }))]);
    expect(res.map(resultText)).toEqual(['Installed Night (a.json)', 'deep.json: not valid JSON (nested too deep)', "gone.json: couldn't read (gone)", 'Installed Dusk (b.json)']);
    expect(prefs.customThemes.map((t) => t.id)).toEqual(['night', 'dusk']);

    for (const t of [...prefs.customThemes]) prefs.removeTheme(t.id);
    prefs.useTheme('light'); prefs.useTheme('dark'); prefs.theme = 'dark';
    prefs.installThemes([parsed('n.json', night)]);
    const items = themeCommands();
    expect(items.map((i) => i.label)).toEqual(['Theme: Dark', 'Theme: Midnight', 'Theme: Dim', 'Theme: High contrast dark', 'Theme: Night', 'Theme: Light', 'Theme: Paper', 'Theme: High contrast light']);
    expect([items.every((i) => i.scoped), rank(items, ''), rank(items, 'paper')[0]?.label, rank(items, 'theme').length, items[0]!.hint]).toEqual([true, [], 'Theme: Paper', items.length, ['Dark', 'in use']]);
    items.find((i) => i.label === 'Theme: Paper')!.run();
    expect([prefs.theme, prefs.lightTheme]).toEqual(['light', 'paper']);
    themeCommands().find((i) => i.label === 'Theme: Night')!.run();
    expect([prefs.theme, prefs.darkTheme, prefs.activeTheme.base]).toEqual(['dark', 'night', 'midnight']);
  });
});
