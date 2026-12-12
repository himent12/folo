/** Corner-framed drop target with centered title, description, and actions. */
import { css } from 'fw';

export interface ViewfinderProps { dragging?: boolean; title: string; description: JSX.Element; actions?: JSX.Element; }

export default function Viewfinder(props: ViewfinderProps) {
  return (
    <div class="vf" class:dragging={props.dragging ?? false}>
      <span class="corner tl" aria-hidden="true"></span><span class="corner tr" aria-hidden="true"></span>
      <span class="corner bl" aria-hidden="true"></span><span class="corner br" aria-hidden="true"></span>
      <div class="center">
        <svg class="example" width="88" height="68" viewBox="0 0 88 68" fill="none" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
          <rect x="20" y="12" width="50" height="40" rx="6" transform="rotate(9 45 32)" stroke="var(--line-strong)" fill="var(--bg-raised)" />
          <g transform="rotate(-7 44 35)" stroke="var(--text-secondary)">
            <rect x="16" y="16" width="50" height="38" rx="5" fill="var(--bg-panel)" />
            <circle cx="31" cy="29" r="4" fill="var(--accent-line)" stroke="none" />
            <path d="M16 45 26 38 34 44 49 29 66 46V49Q66 54 61 54H21Q16 54 16 49Z" fill="var(--accent-muted)" />
          </g>
          <path d="M6 16V6H16M72 6H82V16M6 52V62H16M72 62H82V52" stroke="var(--accent-line)" />
        </svg>
        <p class="title">{props.title}</p>
        <p class="desc">{props.description}</p>
        {props.actions ? <div class="actions">{props.actions}</div> : null}
      </div>
    </div>
  );
}

css`
  .vf { position: relative; display: grid; place-items: center; min-width: 0; padding: var(--vf-pad, var(--space-6)); }
  .vf::before { content: ''; position: absolute; inset: 0; background: radial-gradient(circle, var(--line-strong) 0.8px, transparent 1px) center / 20px 20px; mask-image: radial-gradient(ellipse, transparent 30%, #0008 75%, transparent); pointer-events: none; }
  .corner { position: absolute; width: 28px; height: 28px; border: 0 solid var(--line-strong); transition: border-color var(--dur-fast) var(--ease-standard), inset var(--dur-base) var(--ease-out); }
  .tl { top: 0; left: 0; border-top-width: 2px; border-left-width: 2px; }
  .tr { top: 0; right: 0; border-top-width: 2px; border-right-width: 2px; }
  .bl { bottom: 0; left: 0; border-bottom-width: 2px; border-left-width: 2px; }
  .br { bottom: 0; right: 0; border-bottom-width: 2px; border-right-width: 2px; }
  .dragging .corner { border-color: var(--accent-line); }
  .dragging .tl { top: var(--space-3); left: var(--space-3); }
  .dragging .tr { top: var(--space-3); right: var(--space-3); }
  .dragging .bl { bottom: var(--space-3); left: var(--space-3); }
  .dragging .br { bottom: var(--space-3); right: var(--space-3); }
  .center { position: relative; display: grid; grid-template-columns: minmax(0, 1fr); width: 100%; justify-items: center; gap: var(--space-2); text-align: center; }
  .example { max-height: 56px; margin-bottom: var(--space-2); transition: transform var(--dur-base) var(--ease-out); }
  .dragging .example { transform: translateY(-4px) scale(1.06); }
  .title { font-size: var(--type-xl-size); line-height: var(--type-xl-line); letter-spacing: var(--type-xl-tracking); font-weight: var(--weight-semibold); text-wrap: balance; }
  .desc { color: var(--text-secondary); max-width: 54ch; text-wrap: balance; }
  .actions { width: 100%; display: flex; gap: var(--space-2); margin-top: var(--space-3); flex-wrap: wrap; justify-content: center; }
  @media (max-width: 767px) {
    .corner { width: 20px; height: 20px; }
    .title { font-size: var(--type-lg-size); line-height: var(--type-lg-line); }
    .example { max-height: 44px; }
  }
`;
