/** Renders a model/architecture name (sans) or file/server identifier (mono), optionally as a link. */

export interface IdentProps {
  value: string;
  href?: string;
  title?: string;
  class?: string;
  onclick?: (e: MouseEvent) => void;
  /** Explicit `'name'` (sans) or `'id'` (mono); inferred via `identKind` when omitted. */
  kind?: 'name' | 'id';
}

/** Classifies architecture/model names (`folo-*`, `yolo*`) as `'name'`, and paths/ids as `'id'`. */
export const identKind = (value: string): 'name' | 'id' => (/^(folo|yolo)[a-z0-9]*(-[a-z0-9]+)*$/i.test(value) ? 'name' : 'id');

export default function Ident(props: IdentProps) {
  const cls = () => `ident ${(props.kind ?? identKind(props.value)) === 'id' ? 'mono' : 'name'} ${props.class ?? ''}`;
  return (
    <>
      {props.href ? (
        <a class={cls()} href={props.href} title={props.title} onclick={props.onclick}>{props.value}</a>
      ) : (
        <span class={cls()} title={props.title}>{props.value}</span>
      )}
    </>
  );
}
