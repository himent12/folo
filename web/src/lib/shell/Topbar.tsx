// Sticky top bar (breadcrumbs, offline notice, command palette trigger, theme toggle) + shared FOLO Studio Logo.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Keyboard from '$icons/keyboard';
import Monitor from '$icons/monitor';
import Moon from '$icons/moon';
import Search from '$icons/search';
import Settings from '$icons/settings';
import Sun from '$icons/sun';
import { computed, css, defaults, Index } from 'fw';
import { formatKeys } from '$lib/keys';
import { prefs } from '$lib/prefs';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Kbd from '$lib/ui/Kbd';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { tooltip } from '$lib/ui/tooltip';
import { page } from './crumbs';
import OfflineNotice from './OfflineNotice';
import { showShortcuts } from './shortcuts';

export interface LogoProps { size?: number; wordmark?: boolean; product?: string }

/** Renders the FOLO wordmark lockup (`wordmark: true`) or standalone square mark (`wordmark: false`). */
export function Logo(props: LogoProps) {
  const p = defaults(props, { size: 20, wordmark: true, product: 'Studio' });
  return (
    <span class="logo" class:lockup={p.wordmark}>
      {p.wordmark ? (
        <svg width={(p.size * 0.8 * 207) / 93} height={p.size * 0.8} viewBox="0 0 207 93" fill="none" aria-hidden="true">
          <path d="M16 91V29A20 20 0 0 1 36 9h8" stroke="currentColor" stroke-width="16" />
          <path d="M0 38h38" stroke="currentColor" stroke-width="14" />
          <circle cx="74" cy="61" r="23" stroke="currentColor" stroke-width="16" />
          <path d="M125 1v90" stroke="currentColor" stroke-width="16" />
          <circle class="dot" cx="176" cy="61" r="31" />
        </svg>
      ) : (
        <svg width={p.size} height={p.size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M4.75 21V9.25A4.75 4.75 0 0 1 9.5 4.5h2" stroke="currentColor" stroke-width="4" />
          <path d="M.5 10.625h8" stroke="currentColor" stroke-width="3.5" />
          <circle class="dot" cx="17.25" cy="14.75" r="6.375" />
        </svg>
      )}
      {p.wordmark ? <span class="product">{p.product}</span> : null}
    </span>
  );
}

export default function Topbar(props: { onsearch: () => void }) {
  const parent = computed(() => (page.crumbs.length >= 2 ? page.crumbs[page.crumbs.length - 2] : undefined));
  const themeIcon = computed(() => (prefs.theme === 'dark' ? Moon : prefs.theme === 'light' ? Sun : Monitor));
  const themeDetail = computed(() => {
    const active = prefs.activeTheme, sameAsMode = active.name.toLowerCase() === active.mode;
    return { name: active.name, detail: prefs.theme === 'system' ? (sameAsMode ? 'system' : `system, ${active.mode}`) : sameAsMode ? '' : active.mode };
  });
  const themeAria = computed(() => { const { name, detail } = themeDetail.get(); return `Cycle theme (${name}${detail ? `, ${detail}` : ''})`; });
  const themeTip = computed(() => { const { name, detail } = themeDetail.get(); return `Theme: ${name}${detail ? ` (${detail})` : ''} · click to cycle`; });

  return (
    <header class="topbar" data-tip-chrome>
      {parent.get()
        ? <a href={href(parent.get()?.path ?? '/')} class="mobile-back" aria-label={`Back to ${parent.get()?.label}`}><ChevronLeft size={20} strokeWidth={1.75} /></a>
        : <a href={href('/')} class="mobile-logo" aria-label="FOLO Studio home"><Logo wordmark={false} /></a>}
      <ol class="crumbs" class:top={!parent.get()} aria-label="Breadcrumb">
        <Index each={page.crumbs}>
          {(c, i) => {
            const last = () => i === page.crumbs.length - 1;
            return (
              <>
                <li class:last={last()}>
                  {c().path && !last() ? <a href={href(c().path ?? '')}>{c().label}</a> : <span aria-current={last() ? 'page' : undefined}>{c().label}</span>}
                </li>
                {!last() ? <li class="sep" aria-hidden="true"><ChevronRight size={12} strokeWidth={1.75} /></li> : null}
              </>
            );
          }}
        </Index>
      </ol>
      <OfflineNotice />
      <div class="actions">
        <button class="search" onclick={() => props.onsearch()} aria-label={`Search and commands ${formatKeys('Mod+K').join(' ')}`} aria-keyshortcuts="Control+K Meta+K">
          <Search size={16} strokeWidth={1.75} aria-hidden="true" />
          <span class="search-label">Search and commands</span>{' '}
          <span class="search-keys" aria-hidden="true"><Kbd keys="Mod+K" subtle /></span>
        </button>
        <button class="shortcuts" type="button" aria-label="Keyboard shortcuts" onclick={showShortcuts} use:tooltip={{ text: 'Keyboard shortcuts', keys: keyPrefs.singleKeys ? '?' : undefined, side: 'bottom' }}>
          <Keyboard size={16} strokeWidth={1.75} aria-hidden="true" />
          <span>Shortcuts</span>
        </button>
        <span class="theme-wrap" use:tooltip={{ text: themeTip.get(), side: 'bottom' }}>
          <Button variant="ghost" icon={themeIcon.get()} aria-label={themeAria.get()} onclick={() => prefs.cycleTheme()} />
        </span>
        <span class="mobile-only"><Button variant="ghost" icon={Settings} href={href('/settings')} aria-label="Settings" /></span>
      </div>
    </header>
  );
}

css`
  .logo { display: inline-flex; align-items: center; color: var(--text-primary); }
  .lockup { align-items: baseline; gap: var(--space-1-5); }
  .dot { fill: var(--accent-solid); }
  .product { color: var(--text-secondary); font-size: var(--type-lg-size); font-weight: var(--weight-medium); letter-spacing: -0.02em; line-height: 1; white-space: nowrap; }
  .topbar { position: sticky; top: 0; z-index: var(--z-sticky); height: var(--size-topbar); display: flex; align-items: center; gap: var(--space-4); padding: 0 var(--space-4) 0 var(--space-6); background: color-mix(in srgb, var(--bg-panel) 94%, transparent); backdrop-filter: blur(12px) saturate(1.4); border-bottom: 1px solid var(--line-default); }
  .mobile-logo, .mobile-back, .mobile-only { display: none; }
  .crumbs { display: flex; align-items: center; gap: var(--space-1-5); min-width: 0; flex: 1; }
  .crumbs li { display: flex; align-items: center; min-width: 0; color: var(--text-tertiary); }
  .crumbs li a { color: var(--text-tertiary); border-radius: var(--radius-sm); padding: 2px 4px; margin: -2px -4px; transition: color var(--dur-fast) var(--ease-standard); }
  .crumbs li a:hover { color: var(--text-primary); }
  .crumbs li.last { color: var(--text-primary); font-weight: var(--weight-medium); }
  @media (min-width: 768px) { .crumbs.top li { display: none; } }
  .crumbs li.last span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sep { flex-shrink: 0; color: var(--text-disabled); }
  .crumbs li:not(.last):not(.sep) { flex-shrink: 0; }
  .actions { display: flex; align-items: center; gap: var(--space-2); }
  .theme-wrap { display: inline-flex; }
  .shortcuts { display: inline-flex; align-items: center; gap: var(--space-2); padding: 0 var(--space-2); border-radius: var(--radius-md); height: var(--control-lg); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .shortcuts:hover { background: var(--bg-hover); color: var(--text-primary); }
  @media (min-width: 1024px) {
    .crumbs.top ~ .actions { display: contents; }
    .crumbs.top ~ .actions .search { order: -1; }
    .crumbs:not(.top) ~ .actions .shortcuts span { display: none; }
    .theme-wrap { padding-left: var(--space-3); border-left: 1px solid var(--line-default); }
  }
  .search { display: flex; align-items: center; gap: var(--space-2); height: var(--size-row); width: clamp(260px, 25vw, 400px); padding: 0 var(--space-2) 0 var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-app); color: var(--text-secondary); font-size: var(--type-base-size); transition: border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .search:hover { border-color: var(--line-strong); color: var(--text-secondary); }
  .search-label { flex: 1; text-align: left; }
  @media (max-width: 1023px) {
    .search { width: var(--control-md); padding: 0; justify-content: center; border-color: transparent; background: none; }
    .search:hover { background: var(--bg-hover); }
    .search-label, .search-keys, .shortcuts span { display: none; }
  }
  @media (max-width: 1023px) and (pointer: coarse) { .search, .shortcuts { width: 44px; height: 44px; justify-content: center; } }
  @media (max-width: 767px) {
    .topbar { container: toolbar / inline-size; padding: 0 var(--space-2) 0 var(--space-4); gap: var(--space-2); }
    .actions { gap: 0; }
    .shortcuts { display: none; }
    .mobile-logo, .mobile-only { display: inline-flex; }
    .mobile-logo { flex: none; align-items: center; justify-content: center; width: 44px; height: 44px; margin-inline: calc(-1 * var(--space-3)); border-radius: var(--radius-md); }
    .mobile-logo:hover { background: var(--bg-hover); }
    .mobile-back { display: grid; place-items: center; width: 44px; height: 44px; margin-left: calc(-1 * var(--space-3)); margin-right: calc(-1 * var(--space-2)); border-radius: var(--radius-md); color: var(--text-secondary); }
    .mobile-back:hover { background: var(--bg-hover); color: var(--text-primary); }
    .crumbs li { display: none; }
    .crumbs li.last { display: flex; font-size: var(--type-lg-size); line-height: 20px; font-weight: var(--weight-semibold); letter-spacing: -0.005em; }
  }
  /* On narrow phones Appearance stays available in Settings. Reserve room for the destination. */
  @container toolbar (max-width: 332px) { .theme-wrap { display: none; } }
  @container toolbar (max-width: 376px) { :global(.slot:has(.notice:not(.idle))) ~ .actions .theme-wrap { display: none; } }
`;
