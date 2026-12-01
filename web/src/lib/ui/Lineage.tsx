/** Renders a run's starting checkpoint origin (model link, file id, or scratch text). */
import { css } from 'fw';
import { FROM_SCRATCH, originTip, type Origin } from '$lib/lineage';
import { href } from '$lib/router';
import Ident from './Ident';

export interface LineageProps {
  origin: Origin;
  link?: boolean;
  scratch?: string;
}

export default function Lineage(props: LineageProps) {
  const link = () => props.link ?? true;
  return (
    <>
      {props.origin.kind === 'scratch' ? (
        (props.scratch ?? FROM_SCRATCH)
      ) : props.origin.kind === 'model' ? (
        <Ident
          value={props.origin.label}
          kind="name"
          title={originTip(props.origin)}
          class={link() ? 'lineage-link' : ''}
          href={link() ? href(`/models/${encodeURIComponent((props.origin as { id: string }).id)}`) : undefined}
        />
      ) : (
        <Ident value={props.origin.label} kind="id" title={originTip(props.origin)} />
      )}
    </>
  );
}

css`
  :global(a.ident.lineage-link) { color: inherit; text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  :global(a.ident.lineage-link:hover) { text-decoration-color: var(--text-secondary); }
`;
