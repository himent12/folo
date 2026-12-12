/** Middle-truncating file path preserving the last two path segments while eliding the prefix when narrow. */
import { computed, css } from 'fw';
import { rafResize } from './internal';

export interface PathTextProps {
  path: string;
  class?: string;
}

/** Splits `path` into an elidable `head` and the preserved last two segments (`tail`). */
export function splitPath(path: string): { head: string; tail: string } {
  const trimmed = path.replace(/(?<=[^\\/:])[\\/]+$/, '');
  const cuts = [...trimmed.matchAll(/[\\/]/g)].map((m) => m.index!);
  const at = cuts.length >= 3 ? cuts[cuts.length - 2]! : 0;
  return { head: trimmed.slice(0, at), tail: trimmed.slice(at) || path };
}

function cutWhenNarrow(node: HTMLElement) {
  return rafResize(node, () => {
    const head = node.querySelector<HTMLElement>('.head');
    node.classList.toggle('cut', !!head && head.scrollWidth > head.clientWidth + 1);
  });
}

export default function PathText(props: PathTextProps) {
  const parts = computed(() => splitPath(props.path));
  return (
    <span class={`ui-path mono ${props.class ?? ''}`} title={props.path} use:cutWhenNarrow>
      <span class="sr-only">{props.path}</span>
      {parts.get().head ? (
        <>
          <span class="head" aria-hidden="true">{parts.get().head}</span>
          <span class="ell" aria-hidden="true">…</span>
        </>
      ) : null}
      <span class="tail" aria-hidden="true">{parts.get().tail}</span>
    </span>
  );
}

css`
  .ui-path { display: inline-flex; min-width: 0; max-width: 100%; white-space: nowrap; }
  .head, .tail { overflow: hidden; }
  .head { flex: 0 1 auto; min-width: 0; text-overflow: clip; }
  .ell { display: none; flex: none; font-family: var(--font-sans); }
  .cut .ell { display: inline; }
  .tail { flex: none; max-width: 100%; text-overflow: ellipsis; }
`;
