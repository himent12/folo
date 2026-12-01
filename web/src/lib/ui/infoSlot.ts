// Context slot allowing chart `InfoButton` disclosures to render inline under a panel heading on phones.
import { getContext, setContext, signal } from 'fw';

const KEY = Symbol('info-slot');

/** Content currently displayed inside an `InfoSlot`. */
export interface InfoSlotContent {
  owner: object;
  text?: string;
  children?: () => JSX.Element;
}

export class InfoSlot {
  readonly id: string;
  #content = signal<InfoSlotContent | null>(null);
  get content(): InfoSlotContent | null { return this.#content.get(); }
  set content(v: InfoSlotContent | null) { this.#content.set(v); }
  constructor(id: string) { this.id = id; }
}

/** Provides an `InfoSlot` for descendant chart `InfoButton` components. */
export function provideInfoSlot(id: string): InfoSlot {
  const slot = new InfoSlot(id);
  setContext(KEY, slot);
  return slot;
}

/** Nearest enclosing `InfoSlot`, if any. */
export const infoSlot = (): InfoSlot | undefined => getContext<InfoSlot | undefined>(KEY);
