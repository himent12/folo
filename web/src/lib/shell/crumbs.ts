// Per-page breadcrumb trail and create-action ownership state for the top bar.
import { effect, signal, untrack } from 'fw';

interface Crumb { label: string; path?: string }

const crumbs = signal<Crumb[]>([]), creators = signal(0);
export const page = {
  get crumbs() { return crumbs.get(); },
  set crumbs(v: Crumb[]) { crumbs.set(v); },
  get creators() { return creators.get(); },
  set creators(v: number) { creators.set(v); },
  get ownsCreate() { return creators.get() > 0; },
};

/** Sets the top bar breadcrumbs and updates `document.title`. */
export function setCrumbs(...list: Crumb[]) {
  page.crumbs = list;
  if (typeof document !== 'undefined') document.title = list.at(-1)?.label ? `${list.at(-1)!.label} · FOLO Studio` : 'FOLO Studio';
}

/** Claims the corner create action while the calling component is mounted and `when()` is true. */
export function ownCreateAction(when: () => boolean = () => true) {
  effect(() => {
    if (!when()) return;
    untrack(() => page.creators++);
    return () => untrack(() => page.creators--);
  });
}
