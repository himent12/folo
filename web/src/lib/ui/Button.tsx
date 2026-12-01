/** Action button (or anchor link when `href` is set) with variants, sizes, icons, and loading spinner. */
import { computed, css, defaults, Dynamic, splitProps, type ElementProps } from 'fw';
import Spinner from './Spinner';
import type { IconType } from './types';

export interface ButtonProps extends Omit<ElementProps<'button'>, 'children'> {
  /** `danger` is the quiet destructive control on a page; `destructive` is the solid confirm inside a dialog. */
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'destructive';
  size?: 'sm' | 'md' | 'lg';
  icon?: IconType;
  iconRight?: IconType;
  href?: string;
  loading?: boolean;
  block?: boolean;
  children?: JSX.Element;
}

export default function Button(props: ButtonProps) {
  const p = defaults(props, { variant: 'secondary', size: 'md', loading: false, block: false, class: '', type: 'button' });
  const [, rest] = splitProps(p, ['variant', 'size', 'icon', 'iconRight', 'href', 'loading', 'block', 'disabled', 'children', 'class', 'type']);
  const iconSize = computed(() => (p.size === 'lg' ? 16 : 14));
  const cls = computed(() => `btn ${p.variant} ${p.size} ${p.block ? 'block' : ''} ${p.children ? '' : 'square'} ${p.class}`);

  const inner = () => (
    <>
      {p.loading ? <Spinner size={iconSize.get()} /> : p.icon ? <Dynamic component={p.icon} size={iconSize.get()} strokeWidth={1.75} aria-hidden="true" /> : null}
      {p.children ? <span class="label">{p.children}</span> : null}
      {p.iconRight ? <Dynamic component={p.iconRight} size={iconSize.get()} strokeWidth={1.75} aria-hidden="true" /> : null}
    </>
  );

  return (
    <>
      {p.href && !p.disabled && !p.loading ? (
        <a href={p.href} class={cls.get()} {...(rest as Record<string, unknown>)}>{inner()}</a>
      ) : (
        <button type={p.type} class={cls.get()} disabled={p.disabled || p.loading} aria-busy={p.loading || undefined} {...rest}>{inner()}</button>
      )}
    </>
  );
}

css`
  .btn {
    --h: var(--control-md);
    display: inline-flex; align-items: center; justify-content: center; gap: var(--space-1-5);
    height: var(--h); padding: 0 var(--space-3); border-radius: var(--radius-md);
    font-size: var(--type-base-size); font-weight: var(--weight-medium); line-height: 1;
    white-space: nowrap; user-select: none; border: 1px solid transparent; flex-shrink: 0;
    transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard), box-shadow var(--dur-fast) var(--ease-standard), transform var(--dur-instant) var(--ease-standard);
  }
  .btn:active:not(:disabled) { transform: translateY(0.5px); }
  .btn:focus-visible { border-radius: var(--radius-md); }
  .sm { --h: var(--control-sm); padding: 0 var(--space-2); font-size: var(--type-sm-size); border-radius: var(--radius-sm); gap: var(--space-1); }
  .lg { --h: var(--control-lg); padding: 0 var(--space-4); }
  .square { width: var(--h); padding: 0; }
  .block { width: 100%; }
  .primary { background: var(--accent-solid); color: var(--accent-on); box-shadow: inset 0 1px 0 #ffffff40, 0 0 0 1px #00000014; }
  .primary:hover:not(:disabled) { background: var(--accent-solid-hover); }
  .secondary { background: var(--bg-raised); border-color: var(--line-default); color: var(--text-primary); box-shadow: var(--shadow-sm); }
  .secondary:hover:not(:disabled) { border-color: var(--line-strong); background: color-mix(in srgb, var(--bg-raised), var(--text-primary) 4%); }
  .ghost { color: var(--text-secondary); }
  .ghost:hover:not(:disabled) { background: var(--bg-hover); color: var(--text-primary); }
  .ghost:active:not(:disabled) { background: var(--bg-active); }
  .danger { background: var(--bg-raised); border-color: var(--line-default); color: var(--text-primary); box-shadow: var(--shadow-sm); }
  .danger :global(svg) { color: var(--danger-text); }
  .danger:hover:not(:disabled) { border-color: color-mix(in srgb, var(--danger-solid) 45%, var(--line-default)); background: color-mix(in srgb, var(--bg-raised), var(--danger-solid) 6%); }
  .destructive { background: var(--danger-fill); color: var(--text-inverse); font-weight: var(--weight-medium); }
  .destructive:hover:not(:disabled) { background: var(--danger-fill-hover); }
  :global([data-theme='light']) .primary { border-color: var(--line-default); background-clip: padding-box; box-shadow: 0 1px 2px #0a0e1414; }
  .btn:disabled:not(.ghost, [aria-busy='true']) { background: var(--bg-raised); border-color: var(--line-control); color: var(--text-disabled); box-shadow: none; }
  .ghost:disabled:not([aria-busy='true']) { color: var(--text-disabled); }
  @media (pointer: coarse) {
    .btn { position: relative; }
    .btn::after { content: ''; position: absolute; inset: min(0px, calc((var(--h) - 44px) / 2)) auto; left: 50%; width: max(100%, 44px); translate: -50% 0; }
    .btn.square { --h: 44px; }
    .btn.square::after { display: none; }
  }
  .label { display: inline-flex; align-items: center; gap: var(--space-1-5); }
  @media (max-width: 767px) {
    :global(.cta-row) .btn { --h: 44px; padding: 0 var(--space-4); font-size: var(--type-lg-size); border-radius: var(--radius-md); }
    :global(.cta-row) .btn.square { padding: 0; }
    :global(.cta-stack) > .btn { --h: 44px; flex: 1 0 100%; padding: 0 var(--space-4); font-size: var(--type-lg-size); border-radius: var(--radius-md); }
    :global(.cta-stack) > .primary { order: -1; }
    :global(.cta-stack) > .ghost { background: var(--bg-raised); border-color: var(--line-default); box-shadow: var(--shadow-sm); color: var(--text-primary); }
  }
`;
