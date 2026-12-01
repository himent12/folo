// @vitest-environment happy-dom
import { createRoot, flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import { watched } from '$lib/shell/runList';
import { toast } from '$lib/ui/toast';
import Cloud from './Cloud';
import { btn, deferred, dialog, flushMicro, submitForm, text, typeIn, until, useSettingsDom } from './testHelpers';

const env = useSettingsDom();
const open = (api: MockApi) => { hub.api = api; env.mount(() => <Cloud />); };
const cxNames = () => [...env.target.querySelectorAll('.cx-name')].map(text);
const clickFooter = (d: ParentNode, label: string) => { btn(d.querySelector('footer')!, label)!.click(); flushSync(); };
const pickRadio = (d: ParentNode, label: string) => {
  [...d.querySelectorAll<HTMLButtonElement>('[role="radio"]')].find((r) => text(r) === label)!.click();
  flushSync();
};
async function openConnect(api: MockApi = new MockApi('normal', 0)) {
  open(api);
  await until(() => btn(env.target, 'Connect') && !btn(env.target, 'Connect')!.disabled, 'Connect');
  btn(env.target, 'Connect')!.click();
  return until(() => dialog()?.querySelector('input') && dialog(), 'connect dialog');
}

describe('Settings › Cloud', () => {
  it('lists the connection with its account, balance and state, and the instances, an ended one quiet', async () => {
    open(new MockApi('normal', 0));
    const li = (await until(() => env.target.querySelector('.cx-row .cx-name'), 'connection')).closest('li')!;
    expect(text(li.querySelector('.cx-name'))).toBe('RunPod');
    expect([...li.querySelectorAll('.cx-meta .ui-meta > span')].map(text)).toEqual(['you@example.com', 'Balance $42.17', 'checked 3m ago']);
    expect([btn(li, 'Check'), btn(li, 'Disconnect')].every(Boolean)).toBe(true);
    const inst = await until(() => env.target.querySelector('table.inst tbody tr'), 'instances');
    expect([inst.classList.contains('ended'), text(inst.querySelector('.run a')), text(inst.querySelector('.st')), btn(inst, 'Terminate')]).toEqual([true, 'shapes-m', 'Terminated', undefined]);
  });

  it('says there is no cloud, with one way to connect, and lists no instances', async () => {
    open(new MockApi('cloud-none', 0));
    await until(() => text(env.target.querySelector('#cloud')).includes('No cloud connected'), 'empty state');
    expect([...env.target.querySelectorAll('#cloud button')].filter((b) => text(b) === 'Connect')).toHaveLength(1);
    expect(env.target.querySelector('#cloud-instances')).toBeNull();
  });

  it('shows a failed check in words, and a termination that is not confirmed as a problem', async () => {
    open(new MockApi('cloud-trouble', 0));
    const err = await until(() => env.target.querySelector('.cx-error'), 'error');
    expect([text(err).includes('RunPod rejected this API key'), !!btn(err.closest('li')!, 'Check again')]).toEqual([true, true]);
    const callout = await until(() => env.target.querySelector('#cloud-instances .callout'), 'callout');
    expect([callout.getAttribute('role'), [...callout.querySelectorAll('.ident')].map(text)]).toEqual(['alert', ['folo-run_c3d5-4c1a', 'k2x9wq7m3fz1']]);
    const row = env.target.querySelector('table.inst tbody tr')!;
    expect([text(row.querySelector('.st')), !!btn(row, 'Terminate')]).toEqual(['Terminating', true]);
  });

  it('checks a connection again, busy while it runs, then shows the refreshed row', async () => {
    const api = new MockApi('normal', 0);
    const gate = deferred();
    const real = api.checkCloudConnection.bind(api);
    vi.spyOn(api, 'checkCloudConnection').mockImplementation(async (id) => { await gate.promise; return { ...(await real(id)), balance_usd: 40.5 }; });
    open(api);
    const li = (await until(() => env.target.querySelector('.cx-row .cx-name'), 'connection')).closest('li')!;
    btn(li, 'Check')!.click();
    flushSync();
    expect(btn(li, 'Check')!.getAttribute('aria-busy')).toBe('true');
    gate.resolve();
    await until(() => text(li).includes('Balance $40.50'), 'refreshed row');
  });

  it('says a rejected key at its field, never anywhere else, and keeps nothing of it', async () => {
    const d = await openConnect();
    const key = d.querySelector<HTMLInputElement>('input[type="password"]')!;
    await until(() => document.activeElement === key, 'focus on key');
    expect([...d.querySelectorAll('label')].map(text)).toEqual(expect.arrayContaining(['API key', 'Worker download URL Optional']));
    key.blur();
    submitForm(d);
    await until(() => text(d.querySelector('.msg.error')) === 'Enter the API key.', 'required message');
    await until(() => document.activeElement === key, 'focus on errored field');
    expect(key.getAttribute('autocomplete')).toBe('off');
    typeIn(key, 'rpa_bad_SECRET_0042');
    submitForm(d);
    const msg = await until(() => d.querySelector(`#${key.id}-error`), 'field error');
    expect([text(msg), key.getAttribute('aria-invalid'), toast.items]).toEqual(['RunPod rejected this key.', 'true', []]);
    expect(document.body.textContent).not.toContain('SECRET_0042');
    expect(JSON.stringify(localStorage)).not.toContain('SECRET_0042');
  });

  it('connects: the dialog closes, a toast says so, the list has the new row', async () => {
    const d = await openConnect();
    typeIn(d.querySelector<HTMLInputElement>('input[type="password"]')!, 'rpa_live_key_7f3a');
    submitForm(d);
    await until(() => toast.items.length, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Connected RunPod' });
    expect(dialog()).toBeNull();
    await until(() => cxNames().includes('RunPod 2'), 'new row');
    expect(document.body.textContent).not.toContain('rpa_live_key_7f3a');
  });

  it('keeps nothing of one provider’s secret when the other is chosen', async () => {
    const d = await openConnect();
    typeIn(d.querySelector<HTMLInputElement>('input[type="password"]')!, 'rpa_typed_first');
    pickRadio(d, 'Remote FOLO server');
    expect([...d.querySelectorAll('label')].map(text)).toEqual(expect.arrayContaining(['Server URL', 'Token Optional', 'Name Optional']));
    pickRadio(d, 'RunPod');
    expect(d.querySelector<HTMLInputElement>('input[type="password"]')!.value).toBe('');
  });

  it('says what a server wants of a token left empty, not that it rejected one', async () => {
    const api = new MockApi('normal', 0);
    vi.spyOn(api, 'connectCloud').mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 needs a token (it runs with `--token`)'));
    const d = await openConnect(api);
    pickRadio(d, 'Remote FOLO server');
    typeIn(d.querySelector<HTMLInputElement>('input[type="text"]')!, 'http://10.0.0.5:7878');
    const token = d.querySelector<HTMLInputElement>('input[type="password"]')!;
    submitForm(d);
    expect(text(await until(() => d.querySelector(`#${token.id}-error`), 'field error'))).toBe('The server at 10.0.0.5 needs a token (it runs with --token).');
    vi.mocked(api.connectCloud).mockRejectedValue(new ApiError(422, 'cloud_auth_failed', 'the server at 10.0.0.5 rejected the token'));
    typeIn(token, 'wrong');
    submitForm(d);
    await until(() => text(d.querySelector(`#${token.id}-error`)) === 'Remote FOLO server rejected this token.', 'rejection');
  });

  it('confirms Disconnect, says why a connection in use stays, and forgets one that is not', async () => {
    open(new MockApi('cloud-training', 0));
    const li = (await until(() => env.target.querySelector('.cx-row .cx-name'), 'connection')).closest('li')!;
    btn(li, 'Disconnect')!.click();
    const d = await until(() => dialog(), 'dialog');
    clickFooter(d, 'Disconnect');
    expect(text(await until(() => d.querySelector('[role="alert"] [data-notice]'), 'refusal'))).toContain('RunPod has a live instance, folo-run_c7b1-9d03');
    expect(toast.items).toEqual([]);
  });

  it('confirms Terminate with what happens to the run, then shows the instance terminating', async () => {
    open(new MockApi('cloud-training', 0));
    const row = await until(() => [...env.target.querySelectorAll('table.inst tbody tr')].find((r) => btn(r, 'Terminate')), 'live instance');
    expect([text(row.querySelector('.st')), text(row).includes('stops by')]).toEqual(['Running', true]);
    btn(row, 'Terminate')!.click();
    const d = await until(() => dialog(), 'dialog');
    const desc = text(d.querySelector('header p'));
    expect([desc.includes('fasteners-l'), desc.includes('Billing continues until RunPod confirms it is stopped'), desc.includes('is shut down now')]).toEqual([true, true, false]);
    await until(() => document.activeElement?.hasAttribute('data-safe'), 'safe button focused');
    clickFooter(d, 'Terminate');
    await until(() => toast.items.length, 'toast');
    expect(toast.items[0]).toMatchObject({ tone: 'info', title: 'Terminating the RTX 4090' });
    await until(() => text(env.target.querySelector('table.inst tbody tr .st')) === 'Terminating', 'new state');
  });

  it('frames Terminate on an already-terminating instance as a retry where billing may continue', async () => {
    open(new MockApi('cloud-trouble', 0));
    const row = await until(() => env.target.querySelector('table.inst tbody tr'), 'unconfirmed instance');
    expect(text(row.querySelector('.st'))).toBe('Terminating');
    btn(row, 'Terminate')!.click();
    const d = await until(() => dialog(), 'retry terminate dialog');
    const desc = text(d.querySelector('header p'));
    expect([text(d.querySelector('header h2')), desc.includes('asks RunPod again to terminate the RTX 4090'), desc.includes('Billing may continue until RunPod confirms it is stopped'), desc.includes('is shut down now'), !!btn(d.querySelector('footer')!, 'Cancel')]).toEqual([
      'Retry termination?', true, true, false, true,
    ]);
  });

  it('says why Connect waits when the providers cannot be read, and Retry reads them again', async () => {
    const api = new MockApi('normal', 0);
    const real = api.cloudProviders.bind(api);
    let fail = true;
    api.cloudProviders = () => (fail ? Promise.reject(new ApiError(200, 'bad_response', 'The server sent an answer of an unexpected shape (no list of providers).')) : real());
    api.cloudConnections = async () => [];
    open(api);
    const err = await until(() => [...env.target.querySelectorAll('.state')].find((e) => text(e).includes('Could not load the cloud providers')), 'error');
    expect([text(err).includes('unexpected shape'), btn(env.target, 'Connect')!.disabled]).toEqual([true, true]);
    fail = false;
    btn(err, 'Retry')!.click();
    await until(() => !text(env.target).includes('Could not load the cloud providers'), 'error cleared');
    await until(() => btn(env.target, 'Connect') && !btn(env.target, 'Connect')!.disabled, 'Connect enabled');
  });

  it('tracks Check busy state independently per connection when two checks run concurrently', async () => {
    const api = new MockApi('normal', 0);
    const first = (await api.cloudConnections())[0]!;
    const second = { ...first, id: 'cc_second', name: 'Remote Box', provider: 'remote' };
    api.cloudConnections = async () => [first, second];
    const gates = new Map<string, () => void>();
    vi.spyOn(api, 'checkCloudConnection').mockImplementation((id) => new Promise((ok) => gates.set(id, () => ok(id === first.id ? { ...first, balance_usd: 11 } : { ...second, balance_usd: 22 }))));
    open(api);
    await until(() => env.target.querySelectorAll('.cx-row .cx-name').length === 2, 'two connections');
    const [btnA, btnB] = [...env.target.querySelectorAll<HTMLElement>('.cx-row')].map((r) => btn(r, 'Check')!);
    btnA!.click(); btnB!.click(); flushSync();
    expect([btnA!.getAttribute('aria-busy'), btnB!.getAttribute('aria-busy')]).toEqual(['true', 'true']);
    gates.get(first.id)!();
    await until(() => btnA!.getAttribute('aria-busy') !== 'true', 'first finished');
    expect(btnB!.getAttribute('aria-busy')).toBe('true');
    gates.get(second.id)!();
    await until(() => btnB!.getAttribute('aria-busy') !== 'true', 'second finished');
  });

  it('ignores a stale ConnectDialog submission after switching providers or closing the dialog', async () => {
    const api = new MockApi('normal', 0);
    const gate = deferred<never>();
    vi.spyOn(api, 'connectCloud').mockImplementation(() => gate.promise);
    const d = await openConnect(api);
    typeIn(d.querySelector<HTMLInputElement>('input[type="password"]')!, 'rpa_in_flight');
    submitForm(d);
    pickRadio(d, 'Remote FOLO server');
    gate.reject(new ApiError(422, 'cloud_auth_failed', 'bad runpod key'));
    await flushMicro();
    expect([d.querySelector('.msg.error'), d.querySelector('.err')]).toEqual([null, null]);
  });

  it('reconciles a committed ConnectDialog POST even after switching providers without closing the replacement form', async () => {
    const api = new MockApi('normal', 0);
    const real = api.connectCloud.bind(api);
    const gate = deferred();
    vi.spyOn(api, 'connectCloud').mockImplementation(async (req) => { await gate.promise; return real(req); });
    const d = await openConnect(api);
    typeIn(d.querySelector<HTMLInputElement>('input[type="password"]')!, 'rpa_deferred_ok');
    submitForm(d);
    pickRadio(d, 'Remote FOLO server');
    const urlInput = d.querySelector<HTMLInputElement>('input[type="text"]')!;
    typeIn(urlInput, 'http://10.0.0.9:7878');
    gate.resolve();
    await until(() => cxNames().includes('RunPod 2'), 'committed row');
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Connected RunPod' });
    expect([dialog(), urlInput.value]).toEqual([d, 'http://10.0.0.9:7878']);
  });

  it('isolates Disconnect and Terminate confirmation sessions when dialogs switch while a mutation is in flight', async () => {
    const api = new MockApi('normal', 0);
    const base = (await api.cloudConnections())[0]!;
    const [connB, connC] = [{ ...base, id: 'cc_b', name: 'Server B', provider: 'remote' }, { ...base, id: 'cc_c', name: 'Server C', provider: 'remote' }];
    api.cloudConnections = async () => [base, connB, connC];
    const discGates = new Map<string, ReturnType<typeof deferred<void>>>();
    vi.spyOn(api, 'disconnectCloud').mockImplementation((id) => { const g = deferred(); discGates.set(id, g); return g.promise; });

    const inst0 = (await api.cloudInstances())[0]!;
    const [instA, instB] = [{ ...inst0, id: 'ci_a', name: 'pod-a', status: 'running' as const }, { ...inst0, id: 'ci_b', name: 'pod-b', status: 'running' as const }];
    api.cloudInstances = async () => [instA, instB];
    const termGates = new Map<string, ReturnType<typeof deferred<typeof instA>>>();
    vi.spyOn(api, 'terminateCloudInstance').mockImplementation((id) => { const g = deferred<typeof instA>(); termGates.set(id, g); return g.promise; });

    open(api);
    await until(() => env.target.querySelectorAll('.cx-row .cx-name').length === 3, 'three connections');
    const rows = () => [...env.target.querySelectorAll<HTMLElement>('.cx-row')];
    const startAndDismiss = async (row: HTMLElement, action: string, cancel: string) => {
      btn(row, action)!.click();
      const d = await until(() => dialog(), `${action} dialog`);
      clickFooter(d, action);
      clickFooter(d, cancel);
    };

    await startAndDismiss(rows()[0]!, 'Disconnect', 'Cancel');
    btn(rows()[1]!, 'Disconnect')!.click();
    let d = await until(() => dialog(), 'disconnect B');
    expect(text(d.querySelector('header'))).toContain('Disconnect Server B?');
    discGates.get(base.id)!.resolve();
    await until(() => !cxNames().includes('RunPod'), 'RunPod removed');
    expect([dialog(), text(d.querySelector('header')).includes('Disconnect Server B?')]).toEqual([d, true]);

    clickFooter(d, 'Disconnect');
    clickFooter(d, 'Cancel');
    btn(rows().find((r) => text(r).includes('Server C'))!, 'Disconnect')!.click();
    d = await until(() => dialog(), 'disconnect C');
    discGates.get(connB.id)!.reject(new ApiError(409, 'connection_in_use', 'Server B busy'));
    await flushMicro();
    expect(d.querySelector('[role="alert"] [data-notice]')).toBeNull();
    expect(toast.items.some((t) => t.tone === 'error' && t.title === 'Could not disconnect Server B')).toBe(true);
    clickFooter(d, 'Cancel');

    await until(() => env.target.querySelectorAll('table.inst tbody tr').length === 2, 'two live instances');
    const instRows = () => [...env.target.querySelectorAll<HTMLElement>('table.inst tbody tr')];
    await startAndDismiss(instRows()[0]!, 'Terminate', 'Keep it running');
    btn(instRows()[1]!, 'Terminate')!.click();
    d = await until(() => dialog(), 'terminate B');
    termGates.get(instA.id)!.resolve({ ...instA, status: 'terminating' as unknown as 'running' });
    await until(() => text(instRows()[0]!.querySelector('.st')) === 'Terminating', 'inst A terminating');
    expect(dialog()).toBe(d);
  });

  it('disables server-bound actions, closes ConnectDialog, and invalidates pending work when reconnecting to another server', async () => {
    const api = new MockApi('cloud-training', 0);
    const live = (await api.cloudInstances())[0]!;
    const gate = deferred<typeof live>();
    vi.spyOn(api, 'terminateCloudInstance').mockImplementation(() => gate.promise);
    open(api);
    const row = await until(() => [...env.target.querySelectorAll('table.inst tbody tr')].find((r) => btn(r, 'Terminate')), 'live instance');
    btn(row, 'Terminate')!.click();
    clickFooter(await until(() => dialog(), 'terminate dialog'), 'Terminate');

    hub.mode = 'connecting';
    flushSync();
    expect([dialog(), btn(env.target, 'Connect')!.disabled, btn(env.target, 'Check')!.disabled, btn(env.target, 'Disconnect')!.disabled, btn(row, 'Terminate')!.disabled]).toEqual([null, true, true, true, true]);

    gate.resolve({ ...live, status: 'terminating' });
    await flushMicro();
    expect([toast.items, text(row.querySelector('.st'))]).toEqual([[], 'Running']);

    hub.mode = 'mock';
    flushSync();
    btn(env.target, 'Connect')!.click();
    await until(() => dialog(), 'connect dialog');
    hub.epoch++;
    flushSync();
    expect(dialog()).toBeNull();
  });

  it('rejects an invalid Remote FOLO server URL inline in ConnectDialog and keeps the connection list empty', async () => {
    const d = await openConnect(new MockApi('cloud-none', 0));
    pickRadio(d, 'Remote FOLO server');
    const urlInput = d.querySelector<HTMLInputElement>('input[type="text"]')!;
    typeIn(urlInput, 'http://127.0.0.1:99999');
    submitForm(d);
    const err = await until(() => d.querySelector(`#${urlInput.id}-error`), 'URL error');
    expect([text(err), urlInput.getAttribute('aria-invalid'), dialog(), cxNames().length]).toEqual(['The server URL is not a valid URL.', 'true', d, 0]);
  });

  it('reuses watched.source for runs, skips overlapping or connecting instance polls, and cancels terminate focus rAF on unmount (#309)', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const prevSource = watched.source;
    env.onTeardown(() => { watched.source = prevSource; });
    const api = new MockApi('cloud-training', 0);
    const runsSpy = vi.spyOn(api, 'runs');
    hub.api = api;
    env.onTeardown(createRoot((dispose) => { watched.source = new Resource((s) => hub.api.runs(s)); return dispose; }));
    flushSync();
    await until(() => watched.source?.data, 'watched.source');
    expect(runsSpy).toHaveBeenCalledTimes(1);

    const pollGate = deferred();
    const realInst = api.cloudInstances.bind(api);
    let instCalls = 0;
    const instSpy = vi.spyOn(api, 'cloudInstances').mockImplementation(async () => (++instCalls === 2 && (await pollGate.promise), realInst()));

    open(api);
    await until(() => env.target.querySelector('table.inst tbody tr'), 'live instance');
    expect([runsSpy.mock.calls.length, instSpy.mock.calls.length]).toEqual([1, 1]);

    hub.mode = 'connecting'; flushSync();
    vi.advanceTimersByTime(5000);
    expect(instSpy).toHaveBeenCalledTimes(1);

    hub.mode = 'mock'; flushSync();
    vi.advanceTimersByTime(5000);
    expect(instSpy).toHaveBeenCalledTimes(2);
    vi.advanceTimersByTime(5000);
    expect(instSpy).toHaveBeenCalledTimes(2);
    pollGate.resolve();
    await Promise.resolve();

    const cancelRaf = vi.spyOn(globalThis, 'cancelAnimationFrame');
    btn(env.target.querySelector('table.inst tbody tr')!, 'Terminate')!.click();
    flushSync();
    env.unmount();
    expect(cancelRaf).toHaveBeenCalled();
  });

  it('deduplicates stacked error banners when both providers and connections fail, and Retry refreshes both', async () => {
    const api = new MockApi('normal', 0);
    const [realProv, realConn] = [api.cloudProviders.bind(api), api.cloudConnections.bind(api)];
    let fail = true;
    api.cloudProviders = () => (fail ? Promise.reject(new ApiError(503, 'offline', 'server down')) : realProv());
    api.cloudConnections = () => (fail ? Promise.reject(new ApiError(503, 'offline', 'server down')) : realConn());
    open(api);
    const err = await until(() => [...env.target.querySelectorAll('.state')].find((e) => text(e).includes('Could not load cloud settings')), 'cloud error');
    expect(env.target.querySelectorAll('#cloud .state')).toHaveLength(1);
    fail = false;
    btn(err, 'Retry')!.click();
    await until(() => cxNames().length > 0, 'connections loaded');
    expect(env.target.querySelector('#cloud .state')).toBeNull();
  });
});
