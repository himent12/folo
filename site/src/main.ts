// Docs site client: theme switch, mobile nav, search, TOC tracking, copy actions, and scrollable table/code cues.
import './styles/base.css';
import './styles/layout.css';
import './styles/prose.css';
import './styles/landing.css';
import './styles/search.css';
import { escapeHtml, highlight, isIndexLoaded, loadIndex, search, type Hit } from './search.ts';

const root = document.body.dataset.root ?? './';
const $ = <T extends Element>(sel: string, from: ParentNode = document) => from.querySelector<T>(sel);
const $$ = <T extends Element>(sel: string, from: ParentNode = document) => [...from.querySelectorAll<T>(sel)];
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, attrs: Record<string, string> = {}) => {
  const node = document.createElement(tag);
  node.className = cls;
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};

// Live region + transient toast feedback.
const live = el('p', 'visually-hidden', { role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });
const toast = el('div', 'toast', { 'aria-hidden': 'true' });
toast.hidden = true;
const toastIcon = el('span', 'toast-icon'), toastMsg = el('span', 'toast-msg');
toast.append(toastIcon, toastMsg);
document.body.append(live, toast);

let announceRaf = 0, toastHideTimer = 0, toastRemoveTimer = 0, toastShowRaf = 0;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const TOAST_SVG = {
  ok: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m3.5 8.5 3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  error: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m4.5 4.5 7 7M11.5 4.5l-7 7" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/></svg>',
};

function announce(msg: string) {
  cancelAnimationFrame(announceRaf);
  live.textContent = '';
  announceRaf = requestAnimationFrame(() => { live.textContent = msg; });
}

function hideToast() {
  clearTimeout(toastHideTimer); clearTimeout(toastRemoveTimer); cancelAnimationFrame(toastShowRaf);
  delete toast.dataset.open;
  if (reducedMotion.matches) toast.hidden = true;
  else toastRemoveTimer = window.setTimeout(() => { if (!('open' in toast.dataset)) toast.hidden = true; }, 180);
}

function showToast(msg: string, state: 'ok' | 'error' = 'ok', duration = state === 'ok' ? 2000 : 2800) {
  clearTimeout(toastHideTimer); clearTimeout(toastRemoveTimer); cancelAnimationFrame(toastShowRaf);
  toast.dataset.state = state;
  toastIcon.innerHTML = TOAST_SVG[state];
  toastMsg.textContent = msg;
  toast.hidden = false;
  if (reducedMotion.matches || 'open' in toast.dataset) toast.dataset.open = '';
  else toastShowRaf = requestAnimationFrame(() => { toast.dataset.open = ''; });
  toastHideTimer = window.setTimeout(hideToast, duration);
}
toast.addEventListener('click', hideToast);

// Theme switch: cycle system -> opposite-of-system -> system-matching.
type ThemePref = 'system' | 'light' | 'dark';
const lightMq = matchMedia('(prefers-color-scheme: light)');
const systemTheme = (): 'light' | 'dark' => (lightMq.matches ? 'light' : 'dark');
const themePref = (): ThemePref => { const s = document.documentElement.dataset.theme; return s === 'light' || s === 'dark' ? s : 'system'; };
const nextThemePref = (pref: ThemePref, sys: 'light' | 'dark'): ThemePref => {
  const order: readonly ThemePref[] = sys === 'dark' ? ['system', 'light', 'dark'] : ['system', 'dark', 'light'];
  return order[(order.indexOf(pref) + 1) % order.length];
};
const themeBtn = $<HTMLButtonElement>('.theme-toggle'), themeColorMeta = $<HTMLMetaElement>('meta[name="theme-color"]');

function syncTheme() {
  const pref = themePref(), sys = systemTheme(), next = nextThemePref(pref, sys);
  const cur = pref === 'system' ? `System (${sys})` : pref === 'light' ? 'Light' : 'Dark';
  const label = `Theme: ${cur}. Switch to ${next} theme`;
  themeBtn?.setAttribute('aria-label', label);
  themeBtn?.setAttribute('title', label);
  if (themeColorMeta) {
    const bg = getComputedStyle(document.documentElement).getPropertyValue('--bg-panel').trim();
    if (bg) themeColorMeta.content = bg;
  }
}
themeBtn?.addEventListener('click', () => {
  const sys = systemTheme(), next = nextThemePref(themePref(), sys);
  if (next === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = next;
  try {
    if (next === 'system') localStorage.removeItem('folo.docs.theme');
    else localStorage.setItem('folo.docs.theme', next);
  } catch {}
  syncTheme();
  announce(next === 'system' ? `Theme set to system (${sys})` : `Theme set to ${next}`);
});
lightMq.addEventListener('change', syncTheme);
addEventListener('storage', (e) => {
  if (e.key !== 'folo.docs.theme' && e.key !== null) return;
  if (e.newValue === 'light' || e.newValue === 'dark') document.documentElement.dataset.theme = e.newValue;
  else delete document.documentElement.dataset.theme;
  syncTheme();
});
syncTheme();

// Mobile navigation drawer.
const navBtn = $<HTMLButtonElement>('.nav-toggle'), scrim = $<HTMLElement>('.scrim'), sidebar = $<HTMLElement>('#sidebar');
const desktopNav = matchMedia('(min-width: 960px)');
const navInertTargets = $$<HTMLElement>('.skip, #main, .topbar > :not(.nav-toggle)');
const isNavOpen = () => document.documentElement.classList.contains('nav-open');

function setNav(open: boolean, restoreFocus = true) {
  if ((open && desktopNav.matches) || open === isNavOpen()) return;
  document.documentElement.classList.toggle('nav-open', open);
  for (const node of navInertTargets) node.inert = open;
  navBtn?.setAttribute('aria-expanded', String(open));
  navBtn?.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  if (scrim) scrim.hidden = !open;
  if (open && sidebar) ($<HTMLElement>('a[aria-current="page"]', sidebar) ?? $<HTMLElement>('a', sidebar))?.focus();
  else if (!open && restoreFocus) navBtn?.focus();
}
navBtn?.addEventListener('click', () => setNav(!isNavOpen()));
scrim?.addEventListener('click', () => setNav(false));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && isNavOpen() && !dialog?.open) { e.preventDefault(); setNav(false); } });
sidebar?.addEventListener('focusout', (e) => {
  const to = e.relatedTarget as Node | null;
  if (isNavOpen() && to && !sidebar.contains(to) && to !== navBtn) setNav(false, false);
});
desktopNav.addEventListener('change', (e) => { if (e.matches) setNav(false, false); });
$<HTMLElement>('a[aria-current="page"]', sidebar ?? document)?.scrollIntoView({ block: 'center' });

// Search dialog.
const dialog = $<HTMLDialogElement>('#search'), input = $<HTMLInputElement>('#search-input');
const results = $<HTMLUListElement>('#search-results'), status = $<HTMLElement>('.search-status', dialog ?? document);
const retryBtn = $<HTMLButtonElement>('.search-retry', dialog ?? document);
let hits: Hit[] = [], active = -1, searchSeq = 0, indexError = false, lastPointerX = Number.NaN, lastPointerY = Number.NaN;

document.addEventListener('pointermove', (e) => {
  if (e.pointerType !== 'touch' && !dialog?.open) { lastPointerX = e.clientX; lastPointerY = e.clientY; }
}, { passive: true });

function renderHits(query: string) {
  if (!results || !status || !input) return;
  const terms = [...new Set(query.toLowerCase().split(/\s+/).filter(Boolean))];
  results.innerHTML = hits.map((h, i) =>
    `<li class="search-result" id="sr-${i}" data-index="${i}" role="option" aria-selected="${i === active}"><a href="${h.href}" tabindex="-1"><span class="sr-path">${escapeHtml(h.path)}</span><span class="sr-title">${highlight(h.title, terms)}</span><span class="sr-snippet">${h.snippet}</span></a></li>`,
  ).join('');
  results.scrollTop = 0;
  input.setAttribute('aria-expanded', String(hits.length > 0));
  if (active >= 0) input.setAttribute('aria-activedescendant', `sr-${active}`);
  else input.removeAttribute('aria-activedescendant');
  status.textContent = !query.trim() ? 'Type to search every page. ↑ ↓ to move, Enter to open.'
    : hits.length ? `${hits.length === 30 ? 'Top 30' : hits.length} result${hits.length === 1 ? '' : 's'}. ↑ ↓ to move, Enter to open.`
    : `No results for “${query.trim()}”.`;
}

async function runSearch(fromRetry = false) {
  if (!input || !status || !results || (indexError && !fromRetry)) return;
  const seq = ++searchSeq;
  if (!isIndexLoaded()) {
    indexError = false;
    if (dialog) { delete dialog.dataset.error; dialog.dataset.loading = ''; }
    results.setAttribute('aria-busy', 'true');
    if (retryBtn) { if (document.activeElement === retryBtn && dialog?.open) input.focus(); retryBtn.hidden = true; }
    if (status.textContent !== 'Loading search index…') status.textContent = 'Loading search index…';
  }
  try {
    const all = await loadIndex(root, fromRetry);
    if (seq !== searchSeq) return;
    indexError = false;
    if (dialog) { delete dialog.dataset.loading; delete dialog.dataset.error; }
    results.removeAttribute('aria-busy');
    if (retryBtn) retryBtn.hidden = true;
    hits = search(all, input.value, root);
    active = hits.length ? 0 : -1;
    renderHits(input.value);
  } catch {
    if (seq !== searchSeq) return;
    indexError = true; hits = []; active = -1;
    results.innerHTML = ''; results.scrollTop = 0; results.removeAttribute('aria-busy');
    input.setAttribute('aria-expanded', 'false'); input.removeAttribute('aria-activedescendant');
    if (dialog) { delete dialog.dataset.loading; dialog.dataset.error = ''; }
    status.textContent = 'Search is unavailable: the index did not load.';
    if (retryBtn) retryBtn.hidden = false;
  }
}

function openSearch() {
  if (!dialog || !input) return;
  if (!dialog.open) { setNav(false, true); indexError = false; dialog.showModal(); void runSearch(); }
  input.focus(); input.select();
}

function setActive(next: number, scroll: boolean) {
  if (!hits.length || !input || !results) return;
  const clamped = Math.max(0, Math.min(hits.length - 1, next));
  if (clamped !== active) {
    if (active >= 0) $(`#sr-${active}`, results)?.setAttribute('aria-selected', 'false');
    active = clamped;
    $(`#sr-${active}`, results)?.setAttribute('aria-selected', 'true');
    input.setAttribute('aria-activedescendant', `sr-${active}`);
  }
  if (scroll) $(`#sr-${active}`, results)?.scrollIntoView({ block: 'nearest' });
}

$('.search-trigger')?.addEventListener('click', openSearch);
$('.search-close')?.addEventListener('click', () => dialog?.close());
retryBtn?.addEventListener('click', () => void runSearch(true));
input?.addEventListener('input', () => void runSearch());
input?.addEventListener('keydown', (e) => {
  if (e.isComposing) return;
  const plain = !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
  if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && plain && hits.length) {
    e.preventDefault();
    const by = e.key === 'ArrowDown' ? 1 : -1;
    setActive(active < 0 ? (by > 0 ? 0 : hits.length - 1) : (active + by + hits.length) % hits.length, true);
  } else if ((e.key === 'Home' || e.key === 'End') && plain && hits.length) {
    e.preventDefault(); setActive(e.key === 'Home' ? 0 : hits.length - 1, true);
  } else if (e.key === 'Enter' && hits[active]) {
    e.preventDefault(); dialog?.close(); location.href = hits[active].href;
  } else if (e.key === 'Escape') { e.preventDefault(); dialog?.close(); }
});
dialog?.addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch') return;
  const ignore = Number.isNaN(lastPointerX) || (e.clientX === lastPointerX && e.clientY === lastPointerY);
  lastPointerX = e.clientX; lastPointerY = e.clientY;
  if (ignore) return;
  const idx = Number((e.target as Element).closest<HTMLElement>('.search-result')?.dataset.index);
  if (Number.isInteger(idx) && idx >= 0 && idx < hits.length) setActive(idx, false);
});
dialog?.addEventListener('close', () => {
  if (document.activeElement === document.body || !document.activeElement) $<HTMLElement>('.search-trigger')?.focus();
});
dialog?.addEventListener('click', (e) => {
  if (e.target === dialog || (e.target as Element).closest('.search-result a')) dialog.close();
});

function isTypingTarget(target: EventTarget | null): boolean {
  let cur: Element | null = target instanceof Element ? target : target instanceof Node ? target.parentElement : null;
  if (!cur) return false;
  if (cur.closest('input, textarea, select')) return true;
  while (cur) { if (cur instanceof HTMLElement) return cur.isContentEditable; cur = cur.parentElement; }
  return false;
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !toast.hidden) hideToast();
  if (e.defaultPrevented || e.isComposing) return;
  const isModK = e.key.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey;
  const isSlash = e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && !isTypingTarget(e.target);
  if (isModK || isSlash) { e.preventDefault(); openSearch(); }
});
if (/Mac|iPhone|iPad/.test(navigator.platform)) {
  const kbd = $('.search-trigger .kbd');
  if (kbd) kbd.textContent = '⌘K';
}

// Table of contents tracking.
const tocBox = $<HTMLElement>('.toc'), tocLinks = $$<HTMLAnchorElement>('.toc a');
if (tocLinks.length) {
  const targets = tocLinks
    .map((a) => [a, document.getElementById(decodeURIComponent(a.hash.slice(1)))] as const)
    .filter((x): x is readonly [HTMLAnchorElement, HTMLElement] => !!x[1]);
  let activeTocLink: HTMLAnchorElement | null = null, queued = false;
  const reveal = () => {
    if (!activeTocLink || !tocBox || tocBox.scrollHeight <= tocBox.clientHeight || tocBox.offsetParent === null) return;
    const b = tocBox.getBoundingClientRect(), l = activeTocLink.getBoundingClientRect();
    if (l.top < b.top) tocBox.scrollTop += l.top - b.top;
    else if (l.bottom > b.bottom) tocBox.scrollTop += l.bottom - b.bottom;
  };
  const update = () => {
    queued = false;
    if (!targets.length) return;
    let cur = targets[0];
    for (const t of targets) if (t[1].getBoundingClientRect().top <= 120) cur = t;
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 2) cur = targets[targets.length - 1];
    if (cur[0] !== activeTocLink) {
      activeTocLink?.removeAttribute('aria-current');
      (activeTocLink = cur[0]).setAttribute('aria-current', 'true');
      reveal();
    }
  };
  addEventListener('scroll', () => { if (!queued) requestAnimationFrame(update); queued = true; }, { passive: true });
  addEventListener('resize', () => { update(); reveal(); }, { passive: true });
  update();
}
const tocInline = $<HTMLDetailsElement>('.toc-inline');
tocInline?.addEventListener('click', (e) => {
  if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && (e.target as Element).closest('a')) tocInline.open = false;
});

// Clipboard copy for code blocks and heading anchor links.
const copyTimers = new WeakMap<HTMLElement, number>(), copySeq = new WeakMap<HTMLElement, number>();
let copyOp = 0;

async function copyText(text: string, isCurrent: () => boolean): Promise<boolean> {
  if (navigator.clipboard?.writeText) {
    try { await navigator.clipboard.writeText(text); return true; } catch {}
  }
  if (!isCurrent()) return false;
  const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const ta = document.createElement('textarea');
  ta.value = text; ta.setAttribute('readonly', '');
  Object.assign(ta.style, { position: 'fixed', top: '0', left: '-9999px', opacity: '0' });
  document.body.append(ta);
  try { ta.focus({ preventScroll: true }); ta.select(); ta.setSelectionRange(0, text.length); return document.execCommand('copy'); }
  catch { return false; }
  finally { ta.remove(); prevFocus?.focus({ preventScroll: true }); }
}

async function runCopy(node: HTMLElement, text: string, onDone: (ok: boolean, latest: boolean) => void, onReset?: () => void) {
  const seq = (copySeq.get(node) ?? 0) + 1;
  copySeq.set(node, seq);
  const op = ++copyOp, ok = await copyText(text, () => copyOp === op);
  if (copySeq.get(node) !== seq) return;
  const prev = copyTimers.get(node);
  if (prev !== undefined) clearTimeout(prev);
  node.dataset.copyState = ok ? 'copied' : 'failed';
  onDone(ok, copyOp === op);
  copyTimers.set(node, window.setTimeout(() => { copyTimers.delete(node); delete node.dataset.copyState; onReset?.(); }, ok ? 1600 : 2400));
}

document.addEventListener('click', (e) => {
  const target = e.target instanceof Element ? e.target : null;
  const btn = target?.closest<HTMLButtonElement>('.copy');
  const code = btn?.closest('.code')?.querySelector('pre');
  if (btn && code) {
    const label = btn.querySelector('.copy-label');
    void runCopy(btn, code.textContent ?? '', (ok, latest) => {
      if (label) label.textContent = ok ? 'Copied' : 'Failed';
      if (latest) announce(ok ? 'Copied to the clipboard' : 'Could not copy to the clipboard');
    }, () => { if (label) label.textContent = 'Copy'; });
    return;
  }
  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const anchor = target?.closest<HTMLAnchorElement>('a.h-anchor');
  if (anchor) {
    void runCopy(anchor, anchor.href, (ok, latest) => {
      if (latest) {
        showToast(ok ? 'Link copied' : 'Could not copy link', ok ? 'ok' : 'error');
        announce(ok ? 'Link copied to the clipboard' : 'Could not copy link');
      }
    });
  }
});

// Scrollable tables and code blocks: keyboard access, ARIA labels, and edge cues.
const watchedTables = new WeakSet<HTMLElement>();
function syncTableScrollCue(node: HTMLElement) {
  const host = node.parentElement?.classList.contains('table-frame') ? node.parentElement : node;
  const max = node.scrollWidth - node.clientWidth;
  if (max <= 1) { delete host.dataset.scrollLeft; delete host.dataset.scrollRight; return; }
  if (node.scrollLeft > 1) host.dataset.scrollLeft = ''; else delete host.dataset.scrollLeft;
  if (node.scrollLeft < max - 1) host.dataset.scrollRight = ''; else delete host.dataset.scrollRight;
}

function markScrollers() {
  for (const node of $$<HTMLElement>('.table-wrap, .shiki')) {
    const isTable = node.classList.contains('table-wrap');
    if (isTable && !watchedTables.has(node)) {
      watchedTables.add(node);
      node.addEventListener('scroll', () => syncTableScrollCue(node), { passive: true });
    }
    if (node.scrollWidth > node.clientWidth + 1) {
      node.tabIndex = 0;
      if (isTable) { node.setAttribute('role', 'region'); node.setAttribute('aria-label', 'Table (scrolls sideways)'); }
    } else {
      node.removeAttribute('tabindex'); node.removeAttribute('role'); node.removeAttribute('aria-label');
    }
    if (isTable) syncTableScrollCue(node);
  }
}
markScrollers();
let resizeTimer = 0;
addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = window.setTimeout(markScrollers, 150); });
document.fonts?.ready.then(markScrollers);
