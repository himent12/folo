// Persisted preference enabling or disabling single-character keyboard shortcuts (WCAG 2.1.4).
import { signal } from 'fw';
import { readStorage, writeStorage } from './internal';

const KEY = 'folo.singleKeys', load = () => readStorage(KEY) !== 'off', on = signal(load());
if (typeof window !== 'undefined') window.addEventListener('storage', (e) => (e.key === KEY || e.key === null) && on.set(load()));

export const keyPrefs = {
  get singleKeys() { return on.get(); },
  set singleKeys(v: boolean) { on.set(v); writeStorage(KEY, v ? 'on' : 'off'); },
};
