// In-memory browser history stub for happy-dom tests (`pushState`/`replaceState`/`go` + async `popstate`/`hashchange`).
// Restore with `vi.restoreAllMocks()`.
import { vi } from 'vitest';

export interface TabHistory {
  follow(hash: string): void;
  back(): void;
  forward(): void;
  hashes(): string[];
  at(): number;
  settle(): Promise<void>;
}

/** The tab on its current page; `before`: the hashes of older entries without state, behind it. */
export function tabHistory(before: string[] = []): TabHistory {
  const push = history.pushState.bind(history);
  const replace = history.replaceState.bind(history);
  let entries: { url: string; state: unknown }[] = [
    ...before.map((hash) => ({ url: new URL(hash, location.href).href, state: null })),
    { url: location.href, state: history.state },
  ];
  let at = before.length, moving = 0;

  const add = (state: unknown, url: string | URL | null | undefined) => {
    push(state, '', url);
    entries = [...entries.slice(0, at + 1), { url: location.href, state }];
    at++;
  };
  vi.spyOn(history, 'pushState').mockImplementation((state, _, url) => add(state, url));
  vi.spyOn(history, 'replaceState').mockImplementation((state, _, url) => {
    replace(state, '', url ?? location.href);
    entries[at] = { url: location.href, state };
  });
  vi.spyOn(history, 'go').mockImplementation((delta = 0) => {
    const to = at + delta;
    if (to < 0 || to >= entries.length || delta === 0) return;
    moving++;
    setTimeout(() => {
      moving--;
      const prev = location.hash;
      const entry = entries[(at = to)]!;
      replace(entry.state, '', entry.url);
      window.dispatchEvent(new PopStateEvent('popstate', { state: entry.state }));
      if (location.hash !== prev) window.dispatchEvent(new HashChangeEvent('hashchange'));
    }, 0);
  });

  return {
    follow(hash) { add(null, hash); window.dispatchEvent(new HashChangeEvent('hashchange')); },
    back: () => history.go(-1),
    forward: () => history.go(1),
    hashes: () => entries.map((e) => new URL(e.url).hash),
    at: () => at,
    async settle() {
      for (let quiet = 0; quiet < 2; quiet = moving ? 0 : quiet + 1) await new Promise((done) => setTimeout(done, 0));
    },
  };
}
