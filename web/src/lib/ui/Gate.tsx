/** Wraps a disabled control with a hover tooltip and `aria-describedby` explanation while `reason` is set. */
import { createUniqueId, css, untrack } from 'fw';
import { tooltip } from './tooltip';

export interface GateProps {
  reason: string | null | undefined;
  /** Control render callback receiving the reason element id (`why()`) for `aria-describedby`. */
  children: (why: () => string | undefined) => JSX.Element;
}

export default function Gate(props: GateProps) {
  const uid = createUniqueId();
  const why = () => (props.reason ? `${uid}-why` : undefined);
  const body = () => {
    const children = props.children;
    return untrack(() => children(why));
  };

  return (
    <>
      <span class="gate" class:off={!!props.reason} use:tooltip={props.reason}>{body()}</span>
      {props.reason ? <span class="sr-only" id={`${uid}-why`}>{props.reason}</span> : null}
    </>
  );
}

css`
  .gate { display: inline-flex; }
  .off { cursor: not-allowed; }
  .off > :global(:disabled) { pointer-events: none; }
`;
