// Toast store (`toast.success`, `toast.info`, `toast.error`) and user-facing server error/hint formatting.
import { signal } from 'fw';
import { ApiError } from '$lib/api/client';
import { sentence } from '$lib/format';
import { isOom } from '$lib/oom';

export type ToastTone = 'success' | 'error' | 'info';

/** True when a server hint references API endpoints, MCP tools, or API docs meant for agents. */
export const forAgents = (hint: string) => /\b(?:GET|POST|PUT|PATCH|DELETE) \/api\/|\(MCP\)|docs\/API\.md/.test(hint);

const AGENT_TAIL = /(?::\s*(?:GET|POST|PUT|PATCH|DELETE) \/api\/\S*|\s*\([^()]*\))\s*$/;

/** Strips agent-only endpoints from a server hint, returning actionable user clauses or null. */
export function humanHint(hint: string): string | null {
  if (!forAgents(hint)) return hint;
  const parts: { text: string; sep: string }[] = [];
  let depth = 0;
  let from = 0;
  for (let i = 0; i < hint.length; i++) {
    const c = hint[i];
    if (c === '(') depth++;
    else if (c === ')') depth = Math.max(0, depth - 1);
    else if (depth === 0 && (c === ',' || c === ';') && hint[i + 1] === ' ') {
      parts.push({ text: hint.slice(from, i), sep: hint.slice(i, i + 2) });
      from = i + 2;
    }
  }
  parts.push({ text: hint.slice(from), sep: '' });
  const kept = parts
    .map((p) => ({ ...p, text: (forAgents(p.text) ? p.text.replace(AGENT_TAIL, '') : p.text).trim() }))
    .filter((p) => p.text && !forAgents(p.text));
  return kept.map((p, i) => p.text + (i < kept.length - 1 ? p.sep : '')).join('') || null;
}

const PLAIN_HINTS = new Map<string, string>([['connection_in_use', 'stop its runs and wait until its instances are terminated']]);

/** User-actionable hint for an `ApiError`, substituting plain copy where the endpoint is the subject. */
export function userHint(err: ApiError): string | null {
  if (!err.hint) return null;
  return (forAgents(err.hint) && PLAIN_HINTS.get(err.code)) || humanHint(err.hint);
}

/** Formats an error (and user-facing `ApiError` hint) into a concise sentence or two. */
export function errorDetail(err: unknown): string {
  const message = err instanceof ApiError && isOom(err) ? 'The GPU ran out of memory.' : err instanceof Error ? err.message : String(err);
  if (!(err instanceof ApiError)) return message;
  return [message, userHint(err)].filter((x): x is string => !!x).map((x) => sentence(x, true)).join(' ');
}

export interface Toast {
  id: number;
  tone: ToastTone;
  title: string;
  /** Secondary sentence or `ui/Meta` fact items. */
  detail?: string | string[];
  action?: { label: string; run: () => void };
  /** Auto-dismiss timeout in ms; 0 keeps until dismissed. */
  timeout: number;
  /** Deduplication key replacing earlier toasts for the same action. */
  key?: string;
}

/** Default auto-dismiss timeout (ms) for plain notices. */
export const AUTO_DISMISS_MS = 6000;
/** Auto-dismiss durations by toast kind. */
export const TOAST_MS = { note: AUTO_DISMISS_MS, action: 12_000, error: 20_000 };

export interface ToastOptions {
  key?: string;
}

const same = (a: Omit<Toast, 'id' | 'timeout'>, b: Toast) =>
  a.tone === b.tone && a.title === b.title && JSON.stringify(a.detail ?? null) === JSON.stringify(b.detail ?? null);

class Toasts {
  #items = signal<Toast[]>([]);
  get items(): Toast[] { return this.#items.get(); }
  set items(v: Toast[]) { this.#items.set(v); }
  #id = 0;
  #timers = new Map<number, ReturnType<typeof setTimeout>>();
  #remaining = new Map<number, number>();
  #startedAt = new Map<number, number>();
  #held = false;

  #startTimer(id: number, ms: number) {
    clearTimeout(this.#timers.get(id));
    this.#startedAt.set(id, Date.now());
    this.#timers.set(id, setTimeout(() => this.dismiss(id), ms));
  }

  #dropState(id: number) {
    clearTimeout(this.#timers.get(id));
    this.#timers.delete(id);
    this.#remaining.delete(id);
    this.#startedAt.delete(id);
  }

  show(t: Omit<Toast, 'id' | 'timeout'> & { timeout?: number }): number {
    const id = ++this.#id;
    const timeout = t.tone === 'error' ? TOAST_MS.error : t.action ? TOAST_MS.action : TOAST_MS.note;
    const item: Toast = { timeout, ...t, id };
    for (const old of this.items) if ((t.key !== undefined && old.key === t.key) || same(t, old)) this.dismiss(old.id);
    if (!this.#held && this.items.length >= 4) {
      for (const evicted of this.items.slice(0, this.items.length - 3)) this.#dropState(evicted.id);
    }
    this.items = this.#held ? [...this.items, item] : [...this.items.slice(-3), item];
    if (item.timeout > 0) {
      this.#remaining.set(id, item.timeout);
      if (!this.#held) this.#startTimer(id, item.timeout);
    }
    return id;
  }

  success(title: string, detail?: string, action?: Toast['action'], opts: ToastOptions = {}) {
    return this.show({ tone: 'success', title, detail, action, ...opts });
  }
  info(title: string, detail?: string, action?: Toast['action'], opts: ToastOptions = {}) {
    return this.show({ tone: 'info', title, detail, action, ...opts });
  }
  /** Shows an error toast with formatted detail and hint. */
  error(err: unknown, title = 'Something went wrong', opts: ToastOptions = {}) {
    return this.show({ tone: 'error', title, detail: errorDetail(err), ...opts });
  }
  /** Dismisses toasts matching `key`. */
  clear(key: string) {
    for (const t of this.items) if (t.key === key) this.dismiss(t.id);
  }
  dismiss(id: number) {
    this.#dropState(id);
    this.items = this.items.filter((t) => t.id !== id);
  }
  /** Pauses or resumes auto-dismiss and eviction while pointer or focus is in the stack. */
  hold(on: boolean) {
    if (on === this.#held) return;
    this.#held = on;
    if (on) {
      const now = Date.now();
      for (const t of this.items) {
        if (t.timeout <= 0) continue;
        const started = this.#startedAt.get(t.id);
        const prev = this.#remaining.get(t.id) ?? t.timeout;
        this.#remaining.set(t.id, started !== undefined ? Math.max(0, prev - Math.max(0, now - started)) : prev);
        this.#startedAt.delete(t.id);
      }
      for (const t of this.#timers.values()) clearTimeout(t);
      this.#timers.clear();
    } else {
      const kept = this.items.slice(-4);
      const keptIds = new Set(kept.map((t) => t.id));
      for (const t of this.items) if (!keptIds.has(t.id)) this.#dropState(t.id);
      this.items = kept;
      for (const t of this.items) {
        if (t.timeout <= 0) continue;
        const delay = Math.max(Math.min(t.timeout, 2500), this.#remaining.get(t.id) ?? t.timeout);
        this.#remaining.set(t.id, delay);
        this.#startTimer(t.id, delay);
      }
    }
  }
}

export const toast = new Toasts();
