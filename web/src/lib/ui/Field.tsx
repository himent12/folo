/** Form field wrapper publishing hint/error `aria-describedby` and `aria-invalid` context to child controls. */
import CircleAlert from '$icons/circle-alert';
import { computed, createUniqueId, css } from 'fw';
import CodeText from './CodeText';
import { setField } from './field';

export interface FieldProps {
  label: string;
  for?: string;
  /** Helper text; backticked spans render as mono code (`ui/CodeText`). */
  hint?: string;
  error?: string | null;
  children: JSX.Element;
  aside?: JSX.Element;
  /** Inline one-click correction shown after an error message. */
  fix?: { label: string; apply: () => void } | null;
  /** Marks the field with a subtle "Optional" label suffix. */
  optional?: boolean;
}

export default function Field(props: FieldProps) {
  const uid = createUniqueId();
  const base = computed(() => props.for ?? `field-${uid}`);
  setField({
    get describedby() { return props.error ? `${base.get()}-error` : props.hint ? `${base.get()}-hint` : undefined; },
    get invalid() { return !!props.error; },
  });

  return (
    <div class="field" class:invalid={!!props.error}>
      <div class="top">
        <label for={props.for}>
          {props.label}
          {props.optional ? <span class="optional"> Optional</span> : null}
        </label>
        {props.aside ? <span class="aside">{props.aside}</span> : null}
      </div>
      {props.children}
      {props.error ? (
        <p class="msg error" id={`${base.get()}-error`} role="alert">
          <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
          <span>
            {props.error}
            {props.fix ? (
              <>
                {' '}
                <button type="button" class="fix" onclick={() => props.fix?.apply()}>{props.fix.label}</button>
              </>
            ) : null}
          </span>
        </p>
      ) : props.hint ? (
        <p class="msg" id={`${base.get()}-hint`}><CodeText text={props.hint} /></p>
      ) : null}
    </div>
  );
}

css`
  .field { display: grid; gap: 6px; min-width: 0; }
  .top { display: flex; justify-content: space-between; align-items: baseline; gap: var(--space-2); }
  label { color: var(--text-secondary); font-weight: var(--weight-medium); }
  .aside { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .optional { margin-left: var(--space-1); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .msg { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .msg.error { display: flex; align-items: flex-start; gap: var(--space-1); color: var(--danger-text); }
  .fix {
    display: inline; padding: 0; border: 0; background: none; font: inherit; color: var(--text-primary);
    text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); cursor: pointer; white-space: nowrap;
  }
  @media (pointer: coarse) {
    .fix { position: relative; }
    .fix::after { content: ''; position: absolute; inset: -16px -4px; }
  }
  @media (hover: hover) { .fix:hover { text-decoration-color: currentColor; } }
  .msg.error :global(svg) { flex-shrink: 0; margin-top: 1px; }
`;
