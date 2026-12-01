/** Remediation block pairing a plain-text cause, optional shell command (`CommandLine`), and collapsible `DriverReport`. */
import { computed, css, Index } from 'fw';
import { codeParts } from './CodeText';
import CommandLine from './CommandLine';
import DriverReport from './DriverReport';

export interface RemedyProps {
  cause: string;
  /** Element id on the cause paragraph for `aria-describedby`. */
  id?: string;
  shell?: string;
  command?: string;
  report?: string | null;
  compact?: boolean;
}

export default function Remedy(props: RemedyProps) {
  const parts = computed(() => codeParts(props.cause));
  return (
    <div class="remedy" class:compact={props.compact ?? false}>
      <p class="cause" id={props.id}>
        <Index each={parts.get()}>{(p) => <>{p().code ? <code>{p().text}</code> : p().text}</>}</Index>
      </p>
      {props.command ? (
        <div class="run">
          {props.shell ? <p class="shell">{`In ${props.shell}:`}</p> : null}
          <CommandLine command={props.command!} label={props.shell ? `${props.shell} command` : 'Command'} />
        </div>
      ) : null}
      {props.report ? <DriverReport report={props.report!} /> : null}
    </div>
  );
}

css`
  .remedy { display: grid; gap: var(--space-3); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .remedy.compact { gap: var(--space-2); }
  .cause { max-inline-size: var(--measure); color: var(--text-secondary); text-wrap: pretty; }
  .cause code { font-family: var(--font-mono); white-space: nowrap; }
  .run { display: grid; gap: var(--space-1); min-width: 0; }
  .shell { color: var(--text-tertiary); }
`;
