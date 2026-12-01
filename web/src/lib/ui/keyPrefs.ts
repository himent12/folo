// Persisted preference enabling or disabling single-character keyboard shortcuts (WCAG 2.1.4).
import { signal } from 'fw';
import { readStorage, writeStorage } from './internal';

const KEY = 'folo.singleKeys';
const load = () => readStorage(KEY) !== 'off';

class KeyPrefs {
  #on = signal(load());
  constructor() {
    if (typeof window !== 'undefined') window.addEventListener('storage', (e) => (e.key === KEY || e.key === null) && this.#on.set(load()));
  }
  get singleKeys() { return this.#on.get(); }
  set singleKeys(v: boolean) { this.#on.set(v); writeStorage(KEY, v ? 'on' : 'off'); }
}

export const keyPrefs = new KeyPrefs();
