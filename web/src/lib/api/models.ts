// Reactive models list refreshed automatically when finished runs change, the tab regains focus, or `modelsChanged()`.
import { createRoot, effect, signal, untrack } from 'fw';
import { watched } from '$lib/shell/runList';
import { hub } from './index';
import { Resource } from './resource';
import type { Model, Run } from './types';

const ACTIVE = new Set(['queued', 'running', 'stopping']);
const changes = signal(0);
export const modelsChanged = (): void => { changes.set(changes.peek() + 1); };
export const modelsKey = (runs: readonly Run[]): string =>
  runs.filter((r) => !ACTIVE.has(r.status)).map((r) => `${r.id}:${r.status}:${r.model_id ?? ''}`).sort().join('|');

let watching = false;
function watch() {
  if (watching) return;
  watching = true;
  createRoot(() => {
    let key: string | undefined;
    effect(() => {
      const runs = watched.runs;
      if (!runs) return;
      const next = modelsKey(runs);
      if (key !== undefined && next !== key) untrack(modelsChanged);
      key = next;
    });
    effect(() => { void hub.epoch; key = undefined; });
  });
  if (typeof document !== 'undefined')
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && hub.mode !== 'connecting') modelsChanged(); });
}

export function refreshOnModelsChange(r: { refresh(): Promise<void> }): void {
  watch();
  const seen = untrack(() => changes.get());
  effect(() => { if (changes.get() !== seen) untrack(() => void r.refresh()); });
}

export function modelsResource(): Resource<Model[]> {
  const r = new Resource((s) => hub.api.models(s));
  refreshOnModelsChange(r);
  return r;
}
