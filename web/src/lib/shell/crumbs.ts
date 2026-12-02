// Per-page breadcrumb trail and create-action ownership state for the top bar.
import { effect, signal, untrack } from 'fw';

export interface Crumb { label: string; path?: string }

class PageMeta {
  #crumbs = signal<Crumb[]>([]);
  #creators = signal(0);
  get crumbs(): Crumb[] { return this.#crumbs.get(); }
  set crumbs(v: Crumb[]) { this.#crumbs.set(v); }
  get creators(): number { return this.#creators.get(); }
  set creators(v: number) { this.#creators.set(v); }
  get ownsCreate() { return this.creators > 0; }
}

export const page = new PageMeta();

/** Sets the top bar breadcrumbs and updates `document.title`. */
export function setCrumbs(...crumbs: Crumb[]) {
  page.crumbs = crumbs;
  if (typeof document !== 'undefined') document.title = crumbs.at(-1)?.label ? `${crumbs.at(-1)!.label} · FOLO Studio` : 'FOLO Studio';
}

/** Claims the corner create action while the calling component is mounted and `when()` is true. */
export function ownCreateAction(when: () => boolean = () => true) {
  effect(() => {
    if (!when()) return;
    untrack(() => page.creators++);
    return () => untrack(() => page.creators--);
  });
}
