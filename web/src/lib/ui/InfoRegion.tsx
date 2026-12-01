/** In-place phone disclosure region for chart `InfoButton` definitions (`./infoSlot`). */
import { computed, css } from 'fw';
import type { InfoSlot } from './infoSlot';

export interface InfoRegionProps {
  slot: InfoSlot;
}

export default function InfoRegion(props: InfoRegionProps) {
  const children = computed(() => props.slot.content?.children);
  return (
    <div class="info-region" id={props.slot.id} hidden={!props.slot.content}>
      {children.get() ? children.get() : props.slot.content ? props.slot.content.text : null}
    </div>
  );
}

css`
  .info-region {
    margin: 0 var(--info-inset, var(--space-4)) var(--info-after, var(--space-3)); padding: var(--space-3);
    border-radius: var(--radius-md); background: var(--bg-raised);
    font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-secondary);
  }
  .info-region[hidden] { display: none; }
  .info-region :global(b), .info-region :global(dt) { color: var(--text-primary); font-weight: var(--weight-medium); }
`;
