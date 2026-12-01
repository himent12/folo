/** Single-line horizontally scrollable CLI command with edge fades and one-click clipboard copy. */
import Copy from '$icons/copy';
import { css } from 'fw';
import Button from './Button';
import { fadeScroll } from './fadeScroll';
import { feedback } from './feedback';
import { copyWithFeedback } from './internal';

export interface CommandLineProps {
  command: string;
  label?: string;
  /** Optional detail shown after copying. */
  copied?: string;
}

export default function CommandLine(props: CommandLineProps) {
  const notify = feedback();
  return (
    <div class="cmd">
      <pre class="line" data-scrolls aria-label={props.label ?? 'Command'} use:fadeScroll>
        <code>{props.command}</code>
      </pre>
      <Button size="sm" variant="ghost" icon={Copy} aria-label="Copy command" onclick={() => copyWithFeedback(notify, props.command, 'Command copied', 'Could not copy the command', props.copied)}>
        Copy
      </Button>
    </div>
  );
}

css`
  .cmd {
    display: flex; align-items: center; gap: var(--space-1); min-width: 0;
    padding: var(--space-1) var(--space-1) var(--space-1) var(--space-3);
    border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle);
  }
  .line {
    flex: 1; min-width: 0; overflow-x: auto; scrollbar-width: none; white-space: pre;
    font-family: var(--font-mono); font-size: var(--type-sm-size); line-height: var(--control-sm);
    color: var(--text-primary); border-radius: var(--radius-xs);
  }
  .line::-webkit-scrollbar { display: none; }
  .line:global([data-fade='end']) { mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent); }
  .line:global([data-fade='start']) { mask-image: linear-gradient(90deg, transparent, #000 32px); }
  .line:global([data-fade='both']) { mask-image: linear-gradient(90deg, transparent, #000 32px, #000 calc(100% - 32px), transparent); }
  .line:focus-visible { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
`;
