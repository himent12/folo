// Settings (`#/settings`): connection, cloud, appearance, units, shortcuts, system capabilities, throughput, diagnostics, and about.
import ChevronRight from '$icons/chevron-right';
import CircleCheck from '$icons/circle-check';
import CircleMinus from '$icons/circle-minus';
import CircleSlash from '$icons/circle-slash';
import { computed, css, Dynamic, effect, For, Index, onCleanup, signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { hasCloud } from '$lib/cloud';
import { bytes } from '$lib/format';
import { isApple } from '$lib/keys';
import { prefs, type Units } from '$lib/prefs';
import { href, router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import { returnedToPosition } from '$lib/shell/entryMemory';
import Page from '$lib/shell/Page';
import { landOn } from '$lib/shell/routeFocus';
import { showShortcuts } from '$lib/shell/shortcuts';
import { hasFeature } from '$lib/throughput';
import Button from '$lib/ui/Button';
import DriverReport from '$lib/ui/DriverReport';
import ErrorState from '$lib/ui/ErrorState';
import { fadeScroll } from '$lib/ui/fadeScroll';
import Kbd from '$lib/ui/Kbd';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Remedy from '$lib/ui/Remedy';
import Segmented from '$lib/ui/Segmented';
import Switch from '$lib/ui/Switch';
import type { IconType } from '$lib/ui/types';
import pkg from '../../package.json';
import Appearance from './settings/Appearance';
import { capabilityRows, deviceSummary, driverReport, type CapState } from './settings/capabilities';
import Cloud from './settings/Cloud';
import ConnectionPanel from './settings/ConnectionPanel';
import { isSystemInfo } from './settings/diagnostics';
import DiagnosticsPanel from './settings/DiagnosticsPanel';
import { isHubConnecting, watchHubReset } from './settings/hubReset';
import Row from './settings/Row';
import { SCROLL_KEYS, sectionAt } from './settings/spy';
import Throughput from './settings/Throughput';

const capMarks: Record<CapState, IconType> = { on: CircleCheck, off: CircleMinus, none: CircleSlash };
const paletteKeys = isApple ? '⌘ K' : 'Ctrl K';
const parts = (t: string) => t.split('`').map((text, i) => ({ text, code: i % 2 === 1 }));
const SAMPLE_BYTES = 5_600_000_000;
const HOLD_MS = 3000;

export default function Settings() {
  setCrumbs({ label: 'Settings' });

  const initialPingMs = signal<number | null>(null);
  const initialPingSeq = signal(0);
  const initialPingEpoch = signal<number | null>(null);
  watchHubReset((ep, connecting) => {
    initialPingMs.set(null);
    if (ep !== initialPingEpoch.peek() || connecting) initialPingEpoch.set(null);
    initialPingSeq.set(initialPingSeq.peek() + 1);
  });

  const sys = new Resource(async (s) => {
    const ep = hub.epoch;
    const t0 = performance.now();
    try {
      const data = await hub.api.system(s);
      if (!isSystemInfo(data)) throw new Error('Invalid /api/system response');
      if (!s.aborted && hub.epoch === ep && !isHubConnecting()) {
        initialPingMs.set(performance.now() - t0);
        initialPingEpoch.set(ep);
        initialPingSeq.set(initialPingSeq.peek() + 1);
      }
      return data;
    } catch (e) {
      if (!s.aborted && hub.epoch === ep && !isHubConnecting()) {
        initialPingMs.set(null);
        initialPingSeq.set(initialPingSeq.peek() + 1);
      }
      throw e;
    }
  });

  const caps = computed(() => sys.data?.capabilities);
  const sysFailed = computed(() => hub.mode !== 'connecting' && sys.error !== undefined && !sys.data);
  const pool = computed(() => sys.data?.gpu_pool);
  const capRows = computed(() => (caps.get() ? capabilityRows(caps.get()!, sys.data?.gpus ?? [], sys.data?.cpu_simd) : []));
  const cloud = computed(() => hasCloud(sys.data));
  const sections = computed(() => [
    { id: 'connection', label: 'Connection' },
    ...(cloud.get() ? [{ id: 'cloud', label: 'Cloud' }] : []),
    { id: 'appearance', label: 'Appearance' },
    { id: 'units', label: 'Units' },
    { id: 'shortcuts', label: 'Keyboard shortcuts' },
    ...(caps.get() || sysFailed.get() ? [{ id: 'system', label: 'System' }] : []),
    ...(hasFeature(sys.data, 'throughput') ? [{ id: 'throughput', label: 'Throughput' }] : []),
    { id: 'diagnostics', label: 'Diagnostics' },
    { id: 'about', label: 'About' },
  ]);
  const report = computed(() => {
    const [c, d] = [caps.get(), sys.data];
    return c && d ? driverReport(capRows.get(), c.device, deviceSummary(c, d.gpus, d.cpu.name)) : '';
  });

  // Scroll-spy and mobile jump strip.
  const current = signal('connection');
  let chosen: string | null = null;
  const jumpEl = signal<HTMLElement>();
  let spy = () => {};
  effect(() => {
    let raf = 0;
    const update = () => {
      raf = 0;
      if (chosen) return void current.set(chosen);
      const jump = jumpEl.peek();
      const strip = jump?.offsetParent ? jump.getBoundingClientRect().bottom : 48;
      const tops = sections.peek().flatMap((x) => {
        const el = document.getElementById(x.id);
        return el ? [{ id: x.id, top: el.getBoundingClientRect().top }] : [];
      });
      current.set(sectionAt(tops, strip + 24) ?? 'connection');
    };
    void sections.get();
    void jumpEl.get();
    spy = update;
    const onscroll = () => { if (!raf) raf = requestAnimationFrame(update); };
    const release = () => { if (chosen !== null) { chosen = null; onscroll(); } };
    const onkey = (e: KeyboardEvent) => {
      if (SCROLL_KEYS.has(e.key) && !(e.target as HTMLElement | null)?.closest('input, textarea, select, [role=slider], [role=radiogroup]')) release();
    };
    const onpointer = (e: PointerEvent) => e.target === document.documentElement && release();
    const listeners: [string, EventListener, AddEventListenerOptions?][] = [
      ['scroll', onscroll, { passive: true }],
      ['resize', onscroll],
      ['wheel', release, { passive: true }],
      ['touchmove', release, { passive: true }],
      ['keydown', onkey as EventListener],
      ['pointerdown', onpointer as EventListener],
    ];
    update();
    for (const [ev, fn, opts] of listeners) window.addEventListener(ev, fn, opts);
    return () => {
      cancelAnimationFrame(raf);
      for (const [ev, fn] of listeners) window.removeEventListener(ev, fn);
    };
  });

  effect(() => {
    void current.get();
    const jump = jumpEl.get();
    const on = jump?.querySelector<HTMLElement>('a.on');
    if (!jump || !on || !jump.offsetParent) return;
    const left = on.offsetLeft - jump.offsetLeft;
    if (left - 48 < jump.scrollLeft || left + on.offsetWidth + 48 > jump.scrollLeft + jump.clientWidth)
      jump.scrollTo({ left: Math.max(0, left - (jump.clientWidth - on.offsetWidth) / 2), behavior: 'instant' });
  });

  function goTo(id: string, keyboard = false) {
    chosen = id;
    current.set(id);
    const el = document.getElementById(id);
    if (!el) return;
    el.scrollIntoView({ block: 'start' });
    const target = document.getElementById(`${id}-title`) ?? el;
    if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
    target.focus({ preventScroll: true, ...(keyboard ? {} : { focusVisible: false }) });
    spy();
  }

  const asked = computed(() => (router.route.name === 'settings' ? router.route.query.get('section') : null));
  let opened: string | null = null;
  let jumping = 0;
  let unhold = () => {};
  function hold(id: string) {
    unhold();
    const el = document.getElementById(id);
    const col = el?.parentElement;
    if (!el || !col || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => (chosen === id ? el.scrollIntoView({ block: 'start' }) : unhold()));
    ro.observe(col);
    const t = setTimeout(() => unhold(), HOLD_MS);
    unhold = () => { ro.disconnect(); clearTimeout(t); unhold = () => {}; };
  }
  effect(() => {
    const a = asked.get();
    if (!a) opened = null;
    if (!a || a === opened || !sections.get().some((s) => s.id === a)) return;
    opened = a;
    if (returnedToPosition()) { cancelAnimationFrame(jumping); chosen = null; return; }
    const heading = document.getElementById(`${a}-title`) ?? document.getElementById(a);
    if (heading) {
      if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
      landOn(heading);
    }
    jumping = requestAnimationFrame(() => (goTo(a), hold(a)));
  });
  onCleanup(() => { cancelAnimationFrame(jumping); unhold(); });

  effect(() => {
    const onSection = (e: Event) => {
      const id = (e as CustomEvent<unknown>).detail;
      if (typeof id !== 'string' || !sections.peek().some((s) => s.id === id)) return;
      cancelAnimationFrame(jumping);
      unhold();
      opened = id;
      jumping = requestAnimationFrame(() => (goTo(id), hold(id)));
    };
    window.addEventListener('folo:settings-section', onSection);
    return () => window.removeEventListener('folo:settings-section', onSection);
  });

  const units = signal<Units>(prefs.units);
  effect(() => units.set(prefs.units));

  function jumpTo(id: string, keyboard: boolean) {
    if (router.route.name !== 'settings' || router.location.name !== 'settings') return;
    cancelAnimationFrame(jumping);
    jumping = 0;
    unhold();
    opened = id;
    goTo(id, keyboard);
    if (router.route.query.get('section') !== id) {
      const next = new URLSearchParams(router.route.query);
      next.set('section', id);
      router.go(`/settings?${next.toString()}`, { replace: true });
    }
  }

  return (
    <Page title="Settings" narrow>
      <div class="jump-bar">
        <nav class="jump" aria-label="Settings sections" data-scrolls use:fadeScroll ref={jumpEl}>
          <For each={sections.get()} key={(s) => s.id}>
            {(s) => (
              <a
                href={href(`/settings?section=${s().id}`)}
                class:on={current.get() === s().id}
                aria-current={current.get() === s().id ? 'location' : undefined}
                onclick={(e) => {
                  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
                  e.preventDefault();
                  jumpTo(s().id, e.detail === 0);
                }}
              >
                {s().label}
              </a>
            )}
          </For>
        </nav>
        <span class="jump-more" aria-hidden="true"><ChevronRight size={16} strokeWidth={1.75} /></span>
      </div>

      <div class="col settings-col">
        <ConnectionPanel />
        {cloud.get() ? <Cloud /> : null}
        <Appearance />

        <Panel title="Units" meta="saved in this browser" id="units" divided pad="none">
          <Row
            name="File and memory sizes"
            desc="Binary units match what operating systems and GPU drivers report."
            control={
              <Segmented
                label="Size units"
                bind:value={units}
                onchange={(v) => (prefs.units = v)}
                options={[
                  { value: 'binary', label: 'Binary', meta: bytes(SAMPLE_BYTES, 'binary') },
                  { value: 'metric', label: 'Metric', meta: bytes(SAMPLE_BYTES, 'metric') },
                ]}
              />
            }
          />
        </Panel>

        <Panel title="Keyboard shortcuts" meta="saved in this browser" id="shortcuts" divided pad="none">
          <Row
            class="has-keys"
            name={keyPrefs.singleKeys ? <>Press <Kbd keys="?" /> anywhere for all shortcuts</> : 'All shortcuts'}
            desc="Navigation, the command palette and actions on the current screen."
            control={<Button onclick={showShortcuts}>Show shortcuts</Button>}
          />
          <div class="s-row switch-row">
            <Switch
              label="Single-key shortcuts"
              hint={`N, G then a letter, [, ? and J / K / X in lists. Turn off if you use speech input or press keys by accident; ${paletteKeys} and the arrow keys keep working.`}
              checked={keyPrefs.singleKeys}
              onchange={(v) => (keyPrefs.singleKeys = v)}
            />
          </div>
        </Panel>

        {caps.get() && sys.data ? (
          <Panel title="System" id="system" divided pad="none">
            <Row fact name="Default device" desc={deviceSummary(caps.get()!, sys.data!.gpus, sys.data!.cpu.name)} control={<span class="mono device">{caps.get()?.device}</span>} />
            {pool.get() ? (
              <Row
                fact
                class="pool-row"
                name="FOLO's GPU memory"
                desc={
                  <>
                    <span class="pool num">
                      <Meta>
                        <span>{bytes(pool.get()!.live_bytes, prefs.units)} in use</span>
                        <span>{bytes(pool.get()!.cached_bytes, prefs.units)} cached</span>
                        <span>peak {bytes(pool.get()!.peak_live_bytes, prefs.units)}</span>
                      </Meta>
                    </span>
                    <span class="pool-note">The peak is since the last run started. Cached memory goes back to the driver when a run ends, and after 30 s without predictions.</span>
                  </>
                }
                control={<span class="mono device">{pool.get()?.device}</span>}
              />
            ) : null}
            <ul class="caps s-rows" aria-label="Capabilities">
              <For each={capRows.get()} key={(c) => c.id}>
                {(c) => (
                  <li class="cap">
                    <Row
                      fact
                      name={c().label}
                      desc={<Index each={parts(c().note)}>{(p) => <>{p().code ? <code>{p().text}</code> : p().text}</>}</Index>}
                      control={
                        <span class="cap-state" data-state={c().state}>
                          <Dynamic component={capMarks[c().state]} size={14} strokeWidth={1.75} aria-hidden="true" />
                          {c().word}
                        </span>
                      }
                      below={c().fix ? <div class="cap-fix"><Remedy cause={c().fix!.say} shell={c().fix!.shell} command={c().fix!.command} /></div> : undefined}
                    />
                  </li>
                )}
              </For>
            </ul>
            {capRows.get().some((c) => c.raw) ? <div class="s-row report-row"><DriverReport report={report.get()} /></div> : null}
          </Panel>
        ) : sysFailed.get() ? (
          <Panel title="System" id="system" divided>
            <ErrorState error={sys.error} retry={() => sys.refresh()} compact hint="The System and Cloud sections show once it loads." />
          </Panel>
        ) : null}

        {hasFeature(sys.data, 'throughput') ? <Throughput benchmark={hasFeature(sys.data, 'benchmark')} /> : null}

        <DiagnosticsPanel
          system={initialPingEpoch.get() === hub.epoch ? sys.data : undefined}
          systemError={sys.error ?? sys.stale}
          initialPingMs={initialPingMs.get()}
          initialPingSeq={initialPingSeq.get()}
          studioVersion={pkg.version}
        />

        <Panel title="About" id="about" divided pad="none">
          <dl class="about">
            <div class="s-row fact-row"><dt>FOLO Studio</dt><dd class="num">{pkg.version}</dd></div>
            <div class="s-row fact-row">
              <dt>Server</dt>
              <dd class="num">
                {hub.mode === 'live' ? <><span class="mono">folo serve</span> {hub.version}</> : hub.mode === 'mock' ? <>Built-in demo {hub.version}</> : '—'}
              </dd>
            </div>
            <div class="s-row fact-row"><dt>Documentation</dt><dd>Guides in FOLO's repository</dd></div>
            <div class="s-row fact-row"><dt>Command line</dt><dd class="mono">folo --help</dd></div>
          </dl>
        </Panel>
      </div>
    </Page>
  );
}

css`
  :global(.page:has(.settings-col)) { max-width: calc(880px + 2 * var(--space-6)); }
  .col { display: grid; gap: var(--space-4); min-width: 0; }
  .col :global(section.panel) { scroll-margin-top: var(--space-1); }
  .switch-row :global(.switch) { flex: 1; min-width: 0; }
  .switch-row :global(.switch .hint) { max-inline-size: none; }
  .report-row { display: block; padding-top: var(--space-3); padding-bottom: var(--space-3); }
  .device { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .pool { display: block; color: var(--text-secondary); }
  .pool-note { display: block; }
  .caps { display: grid; }
  .cap-fix { min-width: 0; padding-bottom: var(--space-2); }
  .cap-state { display: inline-flex; align-items: baseline; gap: var(--space-1-5); color: var(--text-secondary); }
  .cap-state > :global(svg) { align-self: center; }
  .cap-state[data-state='on'] { color: var(--text-primary); }
  .cap-state[data-state='on'] :global(svg) { color: var(--success-text); }
  .cap-state:not([data-state='on']) :global(svg) { color: var(--text-tertiary); }
  .cap :global(code) { white-space: nowrap; font-family: var(--font-mono); color: var(--text-secondary); }
  @media (hover: none) and (pointer: coarse) {
    .col :global(.has-keys) { display: none; }
  }
  .about dt { color: var(--text-secondary); }
  .about dd { text-align: right; color: var(--text-primary); }
  .jump-bar { display: none; }
  @media (max-width: 1023px) {
    .jump-bar { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); display: block; margin: 0 calc(-1 * var(--space-6)); background: var(--bg-app); border-bottom: 1px solid var(--line-subtle); }
    .jump { display: flex; align-items: stretch; gap: var(--space-4); height: 44px; padding: 0 var(--space-6); overflow-x: auto; scrollbar-width: none; }
    .jump::-webkit-scrollbar { display: none; }
    .jump:global([data-fade='end']) { mask-image: linear-gradient(to right, #000 calc(100% - 80px), transparent calc(100% - 32px)); }
    .jump:global([data-fade='start']) { mask-image: linear-gradient(to left, #000 calc(100% - 48px), transparent); }
    .jump:global([data-fade='both']) { mask-image: linear-gradient(to right, transparent, #000 48px, #000 calc(100% - 80px), transparent calc(100% - 32px)); }
    .jump-more { position: absolute; top: 0; right: var(--space-2); bottom: 0; display: none; align-items: center; color: var(--text-tertiary); pointer-events: none; }
    .jump:global([data-fade='end']) + .jump-more, .jump:global([data-fade='both']) + .jump-more { display: flex; }
    .jump a { position: relative; flex-shrink: 0; display: flex; align-items: center; height: 100%; color: var(--text-secondary); font-weight: var(--weight-medium); white-space: nowrap; transition: color var(--dur-fast) var(--ease-standard); }
    .jump a::after { content: ''; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; border-radius: 2px 2px 0 0; background: var(--text-primary); transform: scaleX(0); transition: transform var(--dur-base) var(--ease-out); }
    .jump a.on { color: var(--text-primary); }
    .jump a.on::after { transform: scaleX(1); }
    @media (hover: hover) {
      .jump a:hover { color: var(--text-primary); }
    }
    .col :global(section.panel) { scroll-margin-top: calc(44px + var(--space-1)); }
  }
  @media (max-width: 767px) {
    .jump-bar { margin: 0 calc(-1 * var(--space-4)); }
    .jump { padding: 0 var(--space-4); }
  }
  @media (max-width: 1023px) and (pointer: coarse) {
    .jump { height: 52px; }
    .col :global(section.panel) { scroll-margin-top: calc(52px + var(--space-1)); }
  }
`;
