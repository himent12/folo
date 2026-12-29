// Context slot allowing chart `InfoButton` disclosures to render inline under a panel heading on phones.
import { getContext, setContext, signal } from 'fw';

const KEY = Symbol('info-slot');
export interface InfoSlotContent { owner: object; text?: string; children?: () => JSX.Element; }

export class InfoSlot {
  #content = signal<InfoSlotContent | null>(null);
  get content(): InfoSlotContent | null { return this.#content.get(); }
  set content(v: InfoSlotContent | null) { this.#content.set(v); }
  constructor(readonly id: string) {}
}

export function provideInfoSlot(id: string): InfoSlot { const slot = new InfoSlot(id); setContext(KEY, slot); return slot; }
export const infoSlot = (): InfoSlot | undefined => getContext<InfoSlot | undefined>(KEY);
