/** Settings › Connection panel and shared Settings `Row` layout primitive. */
import Check from '$icons/check';
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import FlaskConical from '$icons/flask-conical';
import Plug from '$icons/plug';
import PlugZap from '$icons/plug-zap';
import WifiOff from '$icons/wifi-off';
import { computed, css, effect, onCleanup, signal } from 'fw';
import { HttpApi } from '$lib/api/client';
import { accessCheck, isHealth, NOT_FOLO, refusal, refusedWords } from '$lib/api/handshake';
import { hub } from '$lib/api/index';
import { prefs } from '$lib/prefs';
import Button from '$lib/ui/Button';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import { toast } from '$lib/ui/toast';

export interface RowProps { name: JSX.Element; desc?: JSX.Element; control?: JSX.Element; fact?: boolean; below?: JSX.Element; for?: string; descId?: string; class?: string; }

/** One Settings row: name + description on the left, control or fact on the right, optional full-width `below`. */
export function Row(props: RowProps) {
  return (
    <div class={`s-row ${props.class ?? ''}`} class:fact={!!props.fact}>
      <div class="s-text">
        {props.for ? <label class="s-name" for={props.for}>{props.name}</label> : <p class="s-name">{props.name}</p>}
        {props.desc ? <p class="s-desc" id={props.descId}>{props.desc}</p> : null}
      </div>
      {props.control ? <div class="s-ctl">{props.control}</div> : null}
      {props.below ? <div class="s-below">{props.below}</div> : null}
    </div>
  );
}

type Test = { ok: true; version: string; mock: boolean; ms: number } | { ok: false; message: string } | { ok: null; version: string };
const BAD_ADDRESS = 'Use a full address like http://127.0.0.1:7878.';

/** Trims, strips trailing slashes, and prepends `http://` when no scheme was typed; empty stays empty. */
export function serverAddress(typed: string): string {
  const t = typed.trim();
  if (!t) return '';
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(t)) return `http://${t.replace(/\/+$/, '')}`;
  const i = t.indexOf('://') + 3;
  return t.slice(0, i) + t.slice(i).replace(/\/+$/, '');
}

/** Validates a normalized server address, returning a field error message or null. */
export function addressProblem(address: string): string | null {
  if (!address) return null;
  if (!/^https?:\/\//i.test(address)) return 'The server URL must start with http:// or https://.';
  if (/\s|[?#\\]/.test(address)) return BAD_ADDRESS;
  const after = address.slice(address.indexOf('://') + 3), slash = after.indexOf('/'), authority = slash === -1 ? after : after.slice(0, slash);
  if (!authority || authority.includes('@') || authority.endsWith(':')) return BAD_ADDRESS;
  try { const p = new URL(address); return !p.hostname || p.port === '0' || p.username || p.password ? BAD_ADDRESS : null; } catch { return BAD_ADDRESS; }
}

/** Settings › Connection: live/demo mode status, server URL validation/test/save, and technical details. */
export default function ConnectionPanel() {
  const origin = typeof location === 'undefined' ? '' : location.origin;
  const forced = typeof location !== 'undefined' && new URLSearchParams(location.search).get('mock') === '1';
  const url = signal(prefs.serverUrl), testing = signal(false), saving = signal(false), test = signal<Test | null>(null);
  const normalized = computed(() => serverAddress(url.get())), problem = computed(() => addressProblem(normalized.get()));
  const invalid = computed(() => problem.get() !== null), dirty = computed(() => normalized.get() !== prefs.serverUrl);

  let alive = true, tested = 0, saveSeq = 0, testCtrl: AbortController | null = null;
  onCleanup(() => { alive = false; tested++; saveSeq++; testCtrl?.abort(); testCtrl = null; });
  effect(() => { void normalized.get(); tested++; testCtrl?.abort(); testCtrl = null; test.set(null); testing.set(false); });

  async function runTest() {
    if (invalid.peek()) return;
    testCtrl?.abort();
    const ctrl = (testCtrl = new AbortController()), mine = ++tested, t0 = performance.now();
    testing.set(true); test.set(null);
    try {
      const base = normalized.peek(), within = AbortSignal.any([ctrl.signal, AbortSignal.timeout(3000)]);
      const h: unknown = await new HttpApi(base).health(within);
      if (!alive || mine !== tested) return;
      if (!isHealth(h)) return test.set({ ok: false, message: NOT_FOLO });
      const access = await accessCheck(base, within);
      if (!alive || mine !== tested) return;
      if (access === null) return test.set({ ok: null, version: h.version });
      test.set(access === 'in' ? { ok: true, version: h.version, mock: h.mock, ms: performance.now() - t0 } : { ok: false, message: refusedWords(access) });
    } catch (e) {
      if (!alive || mine !== tested || ctrl.signal.aborted) return;
      const timeout = e instanceof DOMException && (e.name === 'TimeoutError' || e.name === 'AbortError');
      test.set({ ok: false, message: timeout ? 'No answer within 3 s.' : (refusal(e) ?? (e instanceof Error ? e.message : String(e))) });
    } finally {
      if (testCtrl === ctrl) testCtrl = null;
      if (alive && mine === tested) testing.set(false);
    }
  }

  async function save() {
    if (invalid.peek()) return;
    const seq = ++saveSeq;
    saving.set(true); prefs.serverUrl = normalized.peek(); url.set(prefs.serverUrl);
    try {
      await hub.connect();
      if (!alive || seq !== saveSeq) return;
      if (hub.mode === 'live') toast.success('Connected', `folo serve ${hub.version} at ${hub.serverUrl}`);
      else if (forced) toast.info('Saved', 'Demo data stays on while the address has ?mock=1.');
      else if (hub.refused) toast.error(new Error(`${hub.serverUrl}: ${hub.refused} Studio keeps trying.`), 'Saved, but not connected');
      else toast.error(new Error(`No answer from ${hub.serverUrl} yet. Studio keeps trying.`), 'Saved, but not connected');
    } finally { if (alive && seq === saveSeq) saving.set(false); }
  }

  const reloadWith = (edit: (p: URLSearchParams) => void) => { const to = new URL(location.href); edit(to.searchParams); location.assign(to.href); };

  return (
    <Panel title="Connection" id="connection" divided pad="none">
      <Row
        fact
        class="status-row"
        name={
          <span class="s-title" data-mode={hub.offline ? 'offline' : hub.mode}>
            {hub.offline ? <WifiOff class="led-glyph off" size={16} strokeWidth={1.75} aria-hidden="true" />
              : hub.mode === 'mock' ? <FlaskConical class="led-glyph" size={16} strokeWidth={1.75} aria-hidden="true" />
                : hub.mode === 'live' ? <CircleCheck class="led-glyph ok" size={16} strokeWidth={1.75} aria-hidden="true" />
                  : <span class="led" aria-hidden="true"></span>}
            {hub.offline ? (hub.refused ? 'Not connected' : 'Server offline') : hub.mode === 'live' ? <>Connected <span class="mono faint">folo serve {hub.version}</span></> : hub.mode === 'mock' ? 'Using demo data' : 'Connecting…'}
          </span>
        }
        desc={
          <span class="s-line">
            {hub.offline ? (hub.refused ? <><span class="mono">{hub.serverUrl}</span>: {hub.refused} Retrying…</> : <>No answer from <span class="mono">{hub.serverUrl}</span>. Retrying…</>)
              : hub.mode === 'live' ? <span class="mono">{hub.serverUrl}</span> : hub.mode === 'mock' ? 'Sample runs, datasets and models.' : <>Looking for <span class="mono">{hub.serverUrl}</span>.</>}
          </span>
        }
      />

      <Row
        name="Server URL" for="server-url" desc="Leave blank to use this server." descId="server-url-hint"
        control={
          <div class="url-row">
            <Input id="server-url" bind:value={url} placeholder="Same as this page" spellcheck={false} autocomplete="off" invalid={invalid.get()} aria-describedby={problem.get() ? 'server-url-error' : 'server-url-hint'} class="mono-input" onkeydown={(e: KeyboardEvent) => { if (e.key === 'Enter') void runTest(); }} />
            <Button icon={PlugZap} loading={testing.get()} disabled={invalid.get()} onclick={runTest}>Test</Button>
          </div>
        }
        below={
          problem.get() ? <p class="msg error" id="server-url-error" role="alert"><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>{problem.get()}</span></p>
            : test.get() ? (
              <div class="test" class:ok={test.get()!.ok === true} class:unsure={test.get()!.ok === null} role="status">
                {test.get()!.ok === null ? <><CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" /><span>Reachable: <span class="mono">folo serve {(test.get() as Extract<Test, { ok: null }>).version}</span>, but access could not be confirmed.</span></>
                  : test.get()!.ok === true ? <><Check size={14} strokeWidth={2.25} aria-hidden="true" /><span>Reachable: <span class="mono">folo serve {(test.get() as Extract<Test, { ok: true }>).version}</span>{(test.get() as Extract<Test, { ok: true }>).mock ? ' (mock mode)' : ''}</span><span class="num faint">{Math.round((test.get() as Extract<Test, { ok: true }>).ms)} ms</span></>
                    : <><span class="x" aria-hidden="true">×</span><span>{(test.get() as Extract<Test, { ok: false }>).message}</span></>}
              </div>
            ) : undefined
        }
      />

      <div class="s-row foot">
        <details class="tech">
          <summary>Technical details</summary>
          <dl>
            <dt>Requests go to</dt><dd class="mono">{hub.serverUrl}/api</dd>
            {hub.mode === 'mock' ? <><dt>Demo data</dt><dd>On because the address has <span class="mono">?mock=1</span>; remove it to connect to a server.</dd></> : null}
            <dt>A blank URL</dt><dd>Uses the address this page was served from{origin ? <> (<span class="mono">{origin}</span>)</> : null}.</dd>
          </dl>
        </details>
        <div class="row-actions">
          {hub.offline && hub.mode === 'connecting' ? <Button variant="ghost" icon={FlaskConical} onclick={() => reloadWith((p) => p.set('mock', '1'))}>Use demo data</Button> : null}
          {hub.mode === 'mock' && forced ? <Button variant="ghost" icon={Plug} onclick={() => reloadWith((p) => { p.delete('mock'); p.delete('scenario'); })}>Leave demo data</Button> : null}
          <Button variant={dirty.get() ? 'primary' : 'secondary'} loading={saving.get() && !dirty.get()} disabled={invalid.get()} onclick={save}>{dirty.get() ? 'Save and reconnect' : 'Reconnect'}</Button>
        </div>
      </div>
    </Panel>
  );
}

css`
  :global(.s-row) { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-6); min-height: 56px; padding: var(--space-2) var(--space-4); }
  :global(.s-row) + :global(.s-row), :global(.s-row) + :global(.s-rows), :global(.s-rows) + :global(.s-row), :global(.s-rows) > :global(*) + :global(*) { border-top: 1px solid var(--line-subtle); }
  :global(.s-row.fact) { align-items: baseline; }
  .s-text { flex: 1 1 240px; min-width: 0; display: grid; gap: 2px; }
  .s-name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .s-desc { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .s-ctl { flex-shrink: 0; display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); min-width: 0; max-width: 100%; }
  .s-below { flex: 1 0 100%; min-width: 0; }
  .s-title { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .led { flex-shrink: 0; width: 8px; height: 8px; border-radius: 50%; background: var(--text-tertiary); }
  .s-title :global(.led-glyph) { flex-shrink: 0; color: var(--text-tertiary); }
  .s-title :global(.led-glyph.ok) { color: var(--success-text); }
  .s-title :global(.led-glyph.off) { color: var(--danger-text); }
  .s-title .faint { font-weight: var(--weight-regular); }
  .s-line { overflow-wrap: anywhere; }
  .url-row { display: flex; gap: var(--space-2); width: 360px; max-width: 100%; }
  .url-row :global(.input) { flex: 1; }
  .url-row :global(.input input) { width: 0; }
  .url-row :global(.mono-input input) { font-family: var(--font-mono); font-size: var(--type-sm-size); }
  .url-row :global(.mono-input input::placeholder) { font-family: var(--font-sans); font-size: var(--type-base-size); }
  .msg.error { display: flex; align-items: center; gap: var(--space-1-5); padding-bottom: var(--space-2); font-size: var(--type-sm-size); color: var(--danger-text); }
  .test { display: flex; padding-bottom: var(--space-2); align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--danger-text); }
  .test.ok { color: var(--success-text); }
  .test.unsure { color: var(--text-secondary); }
  .test.ok > span:not(.faint) { color: var(--text-primary); }
  .test .faint { margin-left: auto; }
  .x { font-weight: var(--weight-semibold); }
  .tech { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .tech summary { display: flex; align-items: center; gap: var(--space-1); width: max-content; cursor: pointer; list-style: none; }
  .tech summary::-webkit-details-marker { display: none; }
  .tech summary::before { content: ''; width: 5px; height: 5px; margin: 0 2px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform var(--dur-fast) var(--ease-standard); }
  .tech[open] summary::before { transform: rotate(45deg); }
  .tech summary:hover { color: var(--text-secondary); }
  .tech dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: var(--space-1) var(--space-4); margin-top: var(--space-2); }
  .tech dd { color: var(--text-secondary); overflow-wrap: anywhere; }
  .foot { align-items: flex-start; padding-top: var(--space-3); padding-bottom: var(--space-3); }
  .foot .tech { flex: 1 1 240px; min-width: 0; padding-top: 6px; }
  .row-actions { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: var(--space-2); }
  @media (pointer: coarse) { .tech summary { min-height: 44px; } }
  @media (max-width: 767px) { .tech dl { grid-template-columns: minmax(0, 1fr); gap: 0; } .tech dd + dt { margin-top: var(--space-2); } .row-actions, .row-actions :global(.btn) { width: 100%; } }
`;
