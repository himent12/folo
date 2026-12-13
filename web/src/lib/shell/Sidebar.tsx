// Collapsible navigation sidebar with section links, Runs badge/live dot, live run slot, and connection footer.
import PanelLeftClose from '$icons/panel-left-close';
import PanelLeftOpen from '$icons/panel-left-open';
import { computed, css, Dynamic, effect, For, signal, untrack } from 'fw';
import { href, router, section } from '$lib/router';
import Kbd from '$lib/ui/Kbd';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { reducedMotion } from '$lib/ui/motion';
import { tooltip } from '$lib/ui/tooltip';
import { Logo } from './Topbar';
import { mainNav, settingsNav, type NavItem } from './nav';
import { activeRuns, runsBadgeText } from './runList';
import { sidebar } from './sidebarState';

interface SidebarProps { footer?: (collapsed: () => boolean) => JSX.Element; live?: (collapsed: () => boolean) => JSX.Element }

export default function Sidebar(props: SidebarProps) {
  const current = computed(() => section(router.route.name)), slim = computed(() => sidebar.collapsed);
  const anim = signal<'open' | 'close' | null>(null);
  let seen: boolean | undefined;
  effect(() => { const c = slim.get(); if (seen !== undefined && c !== seen) anim.set(reducedMotion() ? null : c ? 'close' : 'open'); seen = c; });
  const collapsed = computed(() => slim.get() && anim.get() !== 'close');
  const snippet = (f?: (collapsed: () => boolean) => JSX.Element) => (f ? untrack(() => f(() => collapsed.get())) : null);
  const badge = computed(() => { const a = activeRuns(); return a.training + a.queued; });

  const item = (n: () => NavItem) => {
    const active = () => current.get() === n().id, runs = () => n().id === 'runs';
    const named = () => (runs() && badge.get() > 0 ? `${n().label}${collapsed.get() ? '' : ` ${badge.get()}`}, ${runsBadgeText()}` : n().label);
    return (
      <li>
        <a href={href(n().path)} class="item" class:active={active()} aria-current={router.route.name === n().id ? 'page' : active() ? 'location' : undefined} aria-label={collapsed.get() || (runs() && badge.get() > 0) ? named() : undefined} use:tooltip={collapsed.get() ? { text: named(), keys: keyPrefs.singleKeys ? n().keys : undefined, side: 'right' } : null}>
          <span class="icon">
            <Dynamic component={n().icon} size={18} strokeWidth={1.75} aria-hidden="true" />
            {runs() && collapsed.get() && activeRuns().live ? <span class="live-dot" aria-hidden="true"></span> : null}
          </span>
          <span class="label">{n().label}</span>{' '}
          {keyPrefs.singleKeys ? <span class="keys" aria-hidden="true"><Kbd keys={n().keys} subtle /></span> : null}
          {runs() && badge.get() > 0 ? <span class="badge num" class:held={activeRuns().held} aria-hidden="true">{badge.get()}</span> : null}
        </a>
      </li>
    );
  };

  const group = (title: string, links: NavItem[]) => (
    <div class="group">
      <div class="group-title" aria-hidden="true">{title}</div>
      <ul class="nav" aria-label={title}><For each={links} key={(n) => n.id}>{(n) => item(n)}</For></ul>
    </div>
  );

  return (
    <div class="shell-rail" class:slim={slim.get()} class:collapsed={collapsed.get()} class:anim-open={anim.get() === 'open'} class:anim-close={anim.get() === 'close'}>
      <nav class="sidebar" aria-label="Main" onanimationend={(e) => e.target === e.currentTarget && anim.set(null)}>
        <div class="head"><a href={href('/')} class="brand" aria-label="FOLO Studio home"><Logo size={collapsed.get() ? 24 : 30} wordmark={!collapsed.get()} /></a></div>
        {group('Workspace', mainNav.slice(0, 4))}
        {group('Tools', mainNav.slice(4))}
        <div class="spacer"></div>
        {props.live ? <div class="live">{snippet(props.live)}</div> : null}
        <ul class="nav">{item(() => settingsNav)}</ul>
        <div class="foot">
          {props.footer ? snippet(props.footer) : null}
          <button class="collapse" onclick={() => sidebar.toggle()} aria-label={collapsed.get() ? 'Expand sidebar' : 'Collapse sidebar'} use:tooltip={{ text: collapsed.get() ? 'Expand sidebar' : 'Collapse sidebar', keys: keyPrefs.singleKeys ? '[' : undefined, side: collapsed.get() ? 'right' : 'top' }}>
            {collapsed.get() ? <PanelLeftOpen size={16} strokeWidth={1.75} /> : <PanelLeftClose size={16} strokeWidth={1.75} />}
          </button>
        </div>
      </nav>
    </div>
  );
}

css`
  .shell-rail { width: var(--size-sidebar); flex-shrink: 0; background: var(--bg-panel); border-right: 1px solid var(--line-subtle); z-index: var(--z-sidebar); }
  .shell-rail.slim { width: var(--size-sidebar-collapsed); }
  .anim-open .sidebar { animation: rail-open var(--dur-slow) var(--ease-standard); }
  .anim-close .sidebar { width: var(--size-sidebar); background: var(--bg-panel); border-right: 1px solid var(--line-subtle); animation: rail-close var(--dur-slow) var(--ease-standard) forwards; }
  @keyframes rail-open { from { clip-path: inset(0 calc(100% - var(--size-sidebar-collapsed)) 0 0); } to { clip-path: inset(0); } }
  @keyframes rail-close { from { clip-path: inset(0); } to { clip-path: inset(0 calc(100% - var(--size-sidebar-collapsed)) 0 0); } }
  .sidebar { position: sticky; top: 0; height: 100dvh; display: flex; flex-direction: column; padding: 0 var(--space-2); overflow-y: auto; overflow-x: hidden; }
  .sidebar > :not(.spacer) { flex-shrink: 0; }
  .head { height: var(--size-topbar); display: flex; align-items: center; padding: 0 var(--space-3); margin-bottom: var(--space-2); }
  .collapsed .head { justify-content: center; padding: 0; }
  .brand { display: inline-flex; padding: var(--space-1); margin: calc(-1 * var(--space-1)); }
  .nav { display: grid; gap: var(--space-0-5); }
  .group-title { padding: var(--space-2) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); color: var(--text-tertiary); }
  .group + .group { margin-top: var(--space-3); }
  .collapsed .group-title { display: none; }
  .collapsed .group + .group { padding-top: var(--space-2); margin-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  @media (max-height: 679px) {
    .group-title { display: none; }
    .group + .group { padding-top: var(--space-2); margin-top: var(--space-2); border-top: 1px solid var(--line-subtle); }
  }
  .collapsed .item { justify-content: center; padding: 0; }
  .item { position: relative; display: flex; align-items: center; gap: var(--space-3); height: var(--size-row); padding: 0 var(--space-3); border-radius: var(--radius-md); color: var(--text-secondary); font-size: var(--type-md-size); line-height: var(--type-md-line); letter-spacing: var(--type-md-tracking); white-space: nowrap; overflow: hidden; transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .item:hover { background: var(--bg-hover); color: var(--text-primary); }
  .item.active { background: var(--accent-muted); color: var(--text-primary); font-weight: var(--weight-semibold); }
  .item.active::before { content: ''; position: absolute; left: 0; width: 3px; height: 50%; border-radius: var(--radius-full); background: var(--accent-line); }
  .active .icon { color: var(--accent-text); }
  @media (pointer: coarse) { .item { height: 44px; } }
  .active .badge:not(.held) { color: var(--accent-on); background: var(--accent-solid); }
  .icon { position: relative; display: inline-flex; flex-shrink: 0; }
  .live-dot { position: absolute; top: -2px; right: -4px; width: 6px; height: 6px; border-radius: 50%; background: var(--accent-line); box-shadow: 0 0 0 2px var(--bg-panel); }
  .badge { display: inline-grid; place-items: center; flex-shrink: 0; min-width: var(--control-xs); height: var(--control-xs); padding: 0 var(--space-1-5); border-radius: var(--radius-full); background: var(--accent-muted); color: var(--accent-text); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); letter-spacing: 0; }
  .label { flex: 1; min-width: 0; }
  .keys { opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  .item:is(:hover, :focus-visible) .keys { opacity: 1; }
  .badge.held { background: var(--bg-active); color: var(--text-secondary); }
  .collapsed .label, .collapsed .keys, .collapsed .badge { display: none; }
  .live { margin-block: var(--space-3); }
  .spacer { flex: 1; }
  .foot { display: flex; align-items: center; gap: var(--space-1); margin-top: var(--space-1); min-height: var(--size-topbar); padding-block: var(--space-2); border-top: 1px solid var(--line-subtle); }
  .collapsed .foot { flex-direction: column; }
  .collapse { display: grid; place-items: center; width: var(--control-md); height: var(--control-md); border-radius: var(--radius-md); color: var(--text-tertiary); margin-left: auto; flex-shrink: 0; }
  .collapsed .collapse { margin: 0 auto; }
  .collapse:hover { background: var(--bg-hover); color: var(--text-primary); }
`;
