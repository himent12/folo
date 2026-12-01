// @vitest-environment happy-dom
import { flush } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { CloudField } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import { fieldMessage } from './ConnectDialog';
import ConnectionPanel, { addressProblem, serverAddress } from './ConnectionPanel';
import { btnHas, typeIn, until, useSettingsDom } from './testHelpers';

const env = useSettingsDom();
const mountPanel = () => {
  env.mount(() => <ConnectionPanel />, { flush: true });
  return env.target.querySelector<HTMLInputElement>('#server-url')!;
};
const testAndExpect = async (expected: string) => {
  btnHas(env.target, 'Test')!.click();
  const el = await until(() => {
    const t = env.target.querySelector('.test');
    return t?.textContent?.includes(expected) ? t : null;
  }, expected);
  return el.classList.contains('ok');
};

describe('serverAddress / addressProblem', () => {
  it('assumes http:// for host:port, keeps a typed scheme, and rejects malformed URLs', () => {
    expect([serverAddress(' localhost:7915/ '), serverAddress('127.0.0.1:7915'), serverAddress('https://folo.example.com'), serverAddress('')]).toEqual([
      'http://localhost:7915', 'http://127.0.0.1:7915', 'https://folo.example.com', '',
    ]);
    for (const ok of ['localhost:7915', '', '[::1]:7878', 'https://folo.example.com/studio', 'https://folo.example.com/@team'])
      expect(addressProblem(serverAddress(ok)), ok).toBeNull();
    expect(addressProblem(serverAddress('ftp://x'))).toBe('The server URL must start with http:// or https://.');
    expect(addressProblem(serverAddress('ftp://'))).toBe('The server URL must start with http:// or https://.');
    for (const bad of [
      'http://a b', 'http://:7878', 'http://', 'http:///studio', '/studio', 'https:/localhost:7878', 'http://localhost:',
      'http://[::1]:', 'http://127.0.0.1:7878\\', 'http://127.0.0.1:7878\\api', 'http://@localhost', 'http://:@localhost',
      'http://localhost:99999', 'http://localhost:abc', 'http://localhost:0', 'http://[::1', 'http://127.0.0.1:7878?foo=1',
      'http://127.0.0.1:7878?', 'http://127.0.0.1:7878#section', 'http://user:pass@127.0.0.1:7878', 'javascript:alert(1)',
    ]) expect(addressProblem(serverAddress(bad)), bad).toBe('Use a full address like http://127.0.0.1:7878.');
  });
});

describe('fieldMessage', () => {
  it("words the server's message about a field by the field's name (Connect a cloud)", () => {
    expect(fieldMessage({ key: 'url', label: 'Server URL' } as CloudField, '`url` must start with https:// or http://')).toBe('The server URL must start with https:// or http://.');
    expect(fieldMessage({ key: 'worker_base_url', label: 'Worker download URL' } as CloudField, '`worker_base_url` has no host')).toBe('The worker download URL has no host.');
  });
});

describe('ConnectionPanel', () => {
  it('drops a test result once the address changes', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const input = mountPanel();
    typeIn(input, 'http://127.0.0.1:1');
    await testAndExpect('Cannot reach the FOLO server');
    typeIn(input, 'localhost:7915');
    expect([env.target.querySelector('.test'), env.target.querySelector('.msg.error')]).toEqual([null, null]);
  });

  it('aborts an in-flight Test when the address changes or Enter starts a new test', async () => {
    const signals: AbortSignal[] = [];
    vi.stubGlobal('fetch', (_url: string, init?: RequestInit) => {
      if (init?.signal) signals.push(init.signal);
      return new Promise<Response>((_, no) => init?.signal?.addEventListener('abort', () => no(new DOMException('aborted', 'AbortError')), { once: true }));
    });
    const input = mountPanel();
    typeIn(input, 'http://127.0.0.1:7878');
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    flush();
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    flush();
    expect([signals.length, signals[0]!.aborted, signals[1]!.aborted]).toEqual([2, true, false]);
    typeIn(input, 'http://127.0.0.1:7879');
    expect(signals[1]!.aborted).toBe(true);
  });

  it('suppresses stale error toast when a second Save supersedes an in-flight connect', async () => {
    const connects: (() => void)[] = [];
    vi.spyOn(hub, 'connect').mockImplementation(() => new Promise<void>((r) => connects.push(r)));
    const input = mountPanel();
    const saveBtn = () => [...env.target.querySelectorAll<HTMLButtonElement>('.row-actions button')].at(-1)!;
    typeIn(input, 'http://127.0.0.1:7871');
    saveBtn().click();
    flush();
    typeIn(input, 'http://127.0.0.1:7872');
    saveBtn().click();
    flush();
    expect(connects).toHaveLength(2);
    hub.mode = 'connecting';
    connects[0]!();
    await Promise.resolve();
    await Promise.resolve();
    expect(toast.items).toEqual([]);
    hub.mode = 'live';
    hub.version = '0.1.0';
    connects[1]!();
    await until(() => toast.items.length === 1, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Connected' });
  });

  it("tests an address by FOLO's health payload, and says what else answered (review studio-2 R1, R4)", async () => {
    let answer = Response.json({ service: 'other' });
    vi.stubGlobal('fetch', async () => answer);
    mountPanel();
    await testAndExpect('This address answered, but not as a FOLO server.');
    answer = new Response('', { status: 401 });
    await testAndExpect('This server asks for sign-in (401).');
    answer = Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false });
    await testAndExpect('Reachable: folo serve 0.1.0');
  });

  it('is green only when the token check lets Studio in: refused is red, a check that cannot tell is neither (#323)', async () => {
    let head: number | 'reset' = 401;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!(url.endsWith('/api/runs') && init?.method === 'HEAD')) return Response.json({ status: 'ok', version: '0.1.0', api: 'v1', mock: false });
      if (head === 'reset') throw new TypeError('Failed to fetch');
      return new Response(null, { status: head });
    });
    mountPanel();
    expect(await testAndExpect("This server needs a token (folo serve --token), which Studio can't send.")).toBe(false);
    head = 403;
    expect(await testAndExpect('This server refuses access (403).')).toBe(false);
    head = 'reset';
    expect(await testAndExpect('Reachable: folo serve 0.1.0, but access could not be confirmed.')).toBe(false);
    head = 404;
    expect(await testAndExpect('but access could not be confirmed.')).toBe(false);
    head = 200;
    expect(await testAndExpect('Reachable: folo serve 0.1.0')).toBe(true);
  });

  it('offers demo data while no server answers, as a choice that reloads with ?mock=1 (v-shell N1)', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    const assign = vi.fn();
    vi.stubGlobal('location', { ...location, href: 'http://127.0.0.1:7878/#/settings', search: '', origin: 'http://127.0.0.1:7878', assign });
    mountPanel();
    expect(btnHas(env.target, 'Use demo data')).toBeUndefined();
    await hub.connect();
    flush();
    expect([hub.mode, env.target.querySelector('.s-title')?.textContent]).toEqual(['connecting', 'Server offline']);
    btnHas(env.target, 'Use demo data')!.click();
    expect(assign).toHaveBeenCalledWith('http://127.0.0.1:7878/?mock=1#/settings');
  });

  it('offers Leave demo data when in forced ?mock=1 mode and reloads without mock or scenario params', () => {
    const assign = vi.fn();
    const stubLoc = (href: string, search: string) => vi.stubGlobal('location', { ...location, href, search, origin: 'http://127.0.0.1:7878', assign });
    const leave = () => [...env.target.querySelectorAll<HTMLButtonElement>('.row-actions button')].find((b) => b.textContent?.includes('Leave demo data'));

    stubLoc('http://127.0.0.1:7878/?mock=1&scenario=error&keep=1#/settings', '?mock=1&scenario=error&keep=1');
    hub.mode = 'mock';
    mountPanel();
    expect(leave()).toBeDefined();
    leave()!.click();
    expect(assign).toHaveBeenCalledWith('http://127.0.0.1:7878/?keep=1#/settings');

    hub.mode = 'live';
    flush();
    expect(leave()).toBeUndefined();

    assign.mockClear();
    stubLoc('http://127.0.0.1:7878/?mock=1#/settings', '?mock=1');
    hub.mode = 'mock';
    mountPanel();
    leave()!.click();
    expect(assign).toHaveBeenCalledWith('http://127.0.0.1:7878/#/settings');

    stubLoc('http://127.0.0.1:7878/#/settings', '');
    hub.mode = 'mock';
    mountPanel();
    expect(leave()).toBeUndefined();
  });
});
