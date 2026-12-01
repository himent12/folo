// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { prefs } from '$lib/prefs';
import { parse, router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Settings from '../Settings';
import { densityLabel, formatDiagnosticsReport, formatPing, isSystemInfo, mergeFeatures, resolveDeviceLabel, safePingError, sanitizeServerUrl } from './diagnostics';
import DiagnosticsPanel from './DiagnosticsPanel';
import { btn, btnHas, deferred, text, until, useSettingsDom } from './testHelpers';

const env = useSettingsDom({ version: '0.4.2' });

describe('diagnostics helpers', () => {
  it('sanitizes URLs to validated HTTP(S) origins and rejects local paths, malformed inputs, and opaque origins', () => {
    expect(sanitizeServerUrl('https://alice:supersecret@folo.example.com:8443/users/alice:pw@other/?token=xyz#frag')).toBe('https://folo.example.com:8443');
    expect(sanitizeServerUrl('127.0.0.1:7878/')).toBe('http://127.0.0.1:7878');
    expect(sanitizeServerUrl('[::1]:7878/api')).toBe('http://[::1]:7878');
    expect(sanitizeServerUrl('', 'http://localhost:5173/?secret=1')).toBe('http://localhost:5173');
    expect([sanitizeServerUrl('', 'null'), sanitizeServerUrl('', '')]).toEqual(['same-origin', 'same-origin']);
    for (const bad of [
      'C:\\Users\\alice\\private-folo', 'C:/Users/alice/private-folo', './private-folo', '../private-folo',
      'private-folo/data', ' https://example.com ', 'file:/home/alice/private-folo', '/etc/passwd',
      '\\\\server\\share\\secret', 'https://user\\@secret.com', 'http://bad host:7878', 'ftp://secret:pass@host/path', 'javascript:alert(1)',
    ]) expect(sanitizeServerUrl(bad), bad).toBe('(invalid URL)');
  });

  it('validates SystemInfo shapes (including nested capabilities and cpu_simd) and classifies errors safely without leaking prose', () => {
    expect(isSystemInfo({ status: 'ok' })).toBe(false);
    expect(isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } })).toBe(false);
    expect(isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: 'yes' } })).toBe(false);
    expect(isSystemInfo({ cpu: { name: 'CPU' }, gpus: [], cpu_simd: { avx2: true, avx_vnni: true, avx512_vnni: false, neon: false, int8_fast: true, int8_kernel: 'AVX-VNNI' } })).toBe(true);
    expect(isSystemInfo(null)).toBe(false);
    expect(resolveDeviceLabel({ status: 'ok' } as never)).toEqual({ id: '—', summary: 'Not loaded' });
    expect(safePingError(new ApiError(0, 'network', 'Failed to fetch', null, 'GET /api/system'))).toBe('Unreachable');
    expect(safePingError(new ApiError(503, 'unavailable', 'secret path C:/Users/alice/data https://u:p@h/?t=1', null, 'GET /api/system'))).toBe('HTTP 503');
    expect(safePingError(new DOMException('timeout', 'TimeoutError'))).toBe('Timed out');
    expect(safePingError(new Error('Invalid /api/system response'))).toBe('Invalid response');
    expect(safePingError(new Error('raw internal stack'))).toBe('Unreachable');
  });

  it('formats ping durations, densities, and validated deduplicated features', () => {
    expect([formatPing(null), formatPing(0.3), formatPing(14.6), formatPing(null, 'HTTP 503')]).toEqual(['Not measured', '<1 ms', '15 ms', 'Failed (HTTP 503)']);
    expect([densityLabel('s'), densityLabel('m'), densityLabel('l')]).toEqual(['Compact (S)', 'Medium (M)', 'Large (L)']);
    expect(mergeFeatures(['throughput', 'cloud', 'https://u:p@host/?t=1'], ['cloud', 'benchmark', '  '])).toEqual(['benchmark', 'cloud', 'throughput']);
  });

  it('formats a sanitized bug-report block omitting credentials, paths, and raw error prose', () => {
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
});

describe('DiagnosticsPanel', () => {
  it('renders live system diagnostics in Settings, supports ?section=diagnostics, and re-measures latency on Ping', async () => {
    const api = new MockApi('normal', 0);
    const base = await api.system();
    let [call, clock] = [0, 100];
    vi.spyOn(performance, 'now').mockImplementation(() => clock);
    vi.spyOn(api, 'system').mockImplementation(async () => {
      if (++call === 1) { clock += 18; return base; }
      clock += 7;
      return { ...base, features: [...(base.features ?? []), 'custom_diag_flag'] };
    });
    hub.api = api;
    router.route = parse('#/settings?section=diagnostics');
    env.mount(() => <Settings />);

    const panel = await until(() => {
      const p = env.target.querySelector<HTMLElement>('#diagnostics');
      return p?.textContent?.includes('18 ms') ? p : null;
    }, 'initial ping');
    for (const expected of ['Built-in demo 0.4.2 (mock)', 'Medium (M)', 'CPU int8 SIMD', 'AVX-VNNI']) expect(panel.textContent).toContain(expected);
    expect(env.target.querySelector('nav.jump a.on')?.getAttribute('href')).toBe('#/settings?section=diagnostics');

    btn(panel, 'Ping')!.click();
    await until(() => panel.textContent?.includes('7 ms'), 'manual ping');
    expect(panel.textContent).toContain('custom_diag_flag');
    expect(panel.querySelector('[role="status"]')?.textContent).toContain('7 ms');
  });

  it('shows failed measurement on quiet refresh errors while preserving last known device details, and rejects invalid payloads', async () => {
    const api = new MockApi('normal', 0);
    const base = await api.system();
    let fail = false;
    vi.spyOn(api, 'system').mockImplementation(async () => {
      if (fail) throw new ApiError(503, 'unavailable', 'Secret /home/alice/path down', null, 'GET /api/system');
      return base;
    });
    hub.api = api;
    env.mount(() => <Settings />);
    const panel = await until(() => {
      const p = env.target.querySelector<HTMLElement>('#diagnostics');
      return p?.textContent?.includes('gpu:0') ? p : null;
    }, 'device');

    fail = true;
    const pingBtn = btn(panel, 'Ping')!;
    pingBtn.click();
    await until(() => panel.querySelector('.diag-err'), 'error');
    expect(panel.textContent).toContain('gpu:0');
    expect(panel.querySelector('[role="status"]')?.textContent).toBe('Server ping failed: HTTP 503');

    vi.spyOn(api, 'system').mockResolvedValueOnce({ cpu: { name: 'CPU' }, gpus: [], capabilities: { device: 'cpu' } } as never);
    pingBtn.click();
    await until(() => panel.querySelector('.diag-err')?.textContent?.includes('Invalid /api/system response'), 'invalid');

    const live = panel.querySelector('[role="status"]')!;
    const seen: string[] = [];
    const obs = new MutationObserver(() => seen.push(live.textContent ?? ''));
    obs.observe(live, { characterData: true, childList: true, subtree: true });
    env.onTeardown(() => obs.disconnect());
    vi.spyOn(api, 'system').mockResolvedValueOnce({ status: 'ok' } as never);
    pingBtn.click();
    await until(() => seen.includes('Server ping failed: Invalid response'), 'repeated live mutation');
  });

  it('preserves manual ping hardware details across a subsequent Resource refresh failure', async () => {
    const api = new MockApi('normal', 0);
    const base = await api.system();
    let mode: 'fail' | 'ok' = 'fail';
    vi.spyOn(api, 'system').mockImplementation(async () => {
      if (mode === 'fail') throw new ApiError(503, 'unavailable', 'Temporary outage', null, 'GET /api/system');
      return { ...base, features: ['manual_ping_feature'] };
    });
    hub.api = api;
    env.mount(() => <Settings />);
    await until(() => env.target.querySelector('#system .err'), 'initial System error');

    mode = 'ok';
    const panel = env.target.querySelector<HTMLElement>('#diagnostics')!;
    btn(panel, 'Ping')!.click();
    await until(() => panel.textContent?.includes('manual_ping_feature'), 'manual ping feature');

    mode = 'fail';
    btnHas(env.target.querySelector('#system')!, 'Retry')!.click();
    await until(() => panel.querySelector('.diag-err'), 'retry error');
    expect([panel.textContent?.includes('manual_ping_feature'), panel.textContent?.includes('gpu:0')]).toEqual([true, true]);
  });

  it('aborts and discards in-flight manual pings when the connection switches', async () => {
    const apiA = new MockApi('normal', 0);
    const sysA = await apiA.system();
    const gate = deferred<typeof sysA>();
    let capturedSignal: AbortSignal | undefined;
    apiA.system = ((sig?: AbortSignal) => { capturedSignal = sig; return gate.promise; }) as typeof apiA.system;
    hub.api = apiA;
    env.mount(() => <DiagnosticsPanel initialPingMs={null} initialPingSeq={0} studioVersion="0.1.0" />, { flush: true });

    const panel = env.target.querySelector<HTMLElement>('#diagnostics')!;
    const pingBtn = btn(panel, 'Ping')!;
    pingBtn.click();
    flushSync();
    expect(capturedSignal?.aborted).toBe(false);

    hub.mode = 'connecting';
    flushSync();
    expect([capturedSignal?.aborted, pingBtn.disabled]).toEqual([true, true]);

    gate.resolve({ ...sysA, features: ['server_a_only'] });
    await Promise.resolve();
    flushSync();
    expect(panel.textContent).not.toContain('server_a_only');
    expect(panel.querySelector('[role="status"]')?.textContent).toBe('');
  });

  it('copies sanitized diagnostics to clipboard, announces status, and passes (err, title) to toast.error on failure', async () => {
    vi.useFakeTimers();
    const api = new MockApi('normal', 0);
    const sys = await api.system();
    hub.api = api;
    prefs.serverUrl = 'http://admin:pw@127.0.0.1:7878/users/alice:pw@h/?token=secret';
    const writeText = vi.fn().mockResolvedValue(undefined);
    env.stubProp(navigator, 'clipboard', { value: { writeText } });

    env.mount(
      () => (
        <DiagnosticsPanel
          system={sys}
          systemError={new ApiError(503, 'unavailable', 'leak /home/alice/secret https://u:p@h/?t=1', null, 'GET /api/system')}
          initialPingMs={null}
          initialPingSeq={1}
          studioVersion="0.1.0"
        />
      ),
      { flush: true },
    );

    const panel = env.target.querySelector<HTMLElement>('#diagnostics')!;
    const copyBtn = () => [...panel.querySelectorAll('button')].find((b) => /Copy diagnostics|Copied/.test(text(b)))!;

    copyBtn().click();
    await until(() => text(copyBtn()) === 'Copied', 'Copied');
    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = writeText.mock.calls[0]![0] as string;
    for (const s of ['FOLO Studio Diagnostics', '- Endpoint: http://127.0.0.1:7878', '- Ping (/api/system): Failed (HTTP 503)']) expect(copied).toContain(s);
    for (const s of ['pw', 'secret', '/home/alice']) expect(copied).not.toContain(s);
    expect(panel.querySelector('[role="status"]')?.textContent).toBe('Diagnostics copied to clipboard');

    vi.advanceTimersByTime(2100);
    flushSync();
    expect(text(copyBtn())).toBe('Copy diagnostics');

    const toastErr = vi.spyOn(toast, 'error').mockImplementation(() => 0);
    const err = new Error('Permission denied');
    writeText.mockRejectedValueOnce(err);
    copyBtn().click();
    await until(() => toastErr.mock.calls.length, 'toast');
    expect(toastErr).toHaveBeenCalledWith(err, 'Could not copy diagnostics');
    expect([text(copyBtn()), panel.querySelector('[role="status"]')?.textContent]).toEqual(['Copy diagnostics', 'Could not copy diagnostics']);

    toastErr.mockClear();
    env.stubProp(navigator, 'clipboard', { value: undefined });
    copyBtn().click();
    await until(() => toastErr.mock.calls.length, 'missing clipboard toast');
    expect(toastErr.mock.calls[0]![1]).toBe('Could not copy diagnostics');
  });
});
