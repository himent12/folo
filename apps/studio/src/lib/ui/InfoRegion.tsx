/** In-place phone disclosure region and context slot for chart `InfoButton` definitions. */
import { computed, css, getContext, setContext, signal } from 'fw';

const INFO_SLOT_KEY = Symbol('info-slot');
export interface InfoSlotContent { owner: object; text?: string; children?: () => JSX.Element; }
export class InfoSlot {
  #content = signal<InfoSlotContent | null>(null);
  get content(): InfoSlotContent | null { return this.#content.get(); }
  set content(v: InfoSlotContent | null) { this.#content.set(v); }
  constructor(readonly id: string) {}
}
export function provideInfoSlot(id: string): InfoSlot { const slot = new InfoSlot(id); setContext(INFO_SLOT_KEY, slot); return slot; }
export const infoSlot = (): InfoSlot | undefined => getContext<InfoSlot | undefined>(INFO_SLOT_KEY);

export interface InfoRegionProps { slot: InfoSlot; }

export default function InfoRegion(props: InfoRegionProps) {
  const children = computed(() => props.slot.content?.children);
  return <div class="info-region" id={props.slot.id} hidden={!props.slot.content}>{children.get() ? children.get() : props.slot.content ? props.slot.content.text : null}</div>;
}

css`
  .info-region { margin: 0 var(--info-inset, var(--space-4)) var(--info-after, var(--space-3)); padding: var(--space-3); border-radius: var(--radius-md); background: var(--bg-raised); font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-secondary); }
  .info-region[hidden] { display: none; }
  .info-region :global(b), .info-region :global(dt) { color: var(--text-primary); font-weight: var(--weight-medium); }
`;
