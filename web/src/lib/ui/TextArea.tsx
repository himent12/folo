/** Multi-line text field matching `ui/Input` styling and automatic Field `aria-describedby` / `aria-invalid` wiring. */
import { bindable, css, defaults, splitProps, type ElementProps } from 'fw';
import { describedBy, getField } from './field';

export interface TextAreaProps extends Omit<ElementProps<'textarea'>, 'value'> {
  value?: string;
  invalid?: boolean;
}

export default function TextArea(props: TextAreaProps) {
  const p = defaults(props, { invalid: false, class: '' });
  const value = bindable(props, 'value', '');
  const [, rest] = splitProps(props, ['value', 'invalid', 'class', 'aria-describedby']);
  const field = getField();

  return (
    <textarea
      class={`ta ${p.class}`}
      bind:value={value}
      aria-invalid={p.invalid || field?.invalid || undefined}
      aria-describedby={describedBy(p['aria-describedby'], field?.describedby)}
      {...rest}
    ></textarea>
  );
}

css`
  .ta {
    display: block; width: 100%; min-width: 0; padding: var(--space-2) 12px; border-radius: var(--radius-md);
    background: var(--bg-inset); border: 1px solid var(--line-control); color: var(--text-primary);
    line-height: var(--type-base-line); resize: vertical; transition: border-color var(--dur-fast) var(--ease-standard);
  }
  :global([data-theme='light']) .ta { background: var(--bg-panel); }
  .ta:hover:not(:disabled, :read-only) { border-color: var(--line-control-hover); }
  .ta:read-only:not(:disabled) { background: transparent; border-color: var(--line-subtle); color: var(--text-secondary); resize: none; }
  .ta:disabled { color: var(--text-disabled); cursor: not-allowed; }
  .ta::placeholder { color: var(--text-tertiary); }
  .ta:focus-visible { outline: var(--size-focus-ring) solid var(--focus); outline-offset: var(--size-focus-offset); }
  @media (pointer: coarse) { .ta { font-size: var(--type-lg-size); } }
`;
