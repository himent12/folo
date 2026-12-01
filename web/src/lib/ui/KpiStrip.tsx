/** Hairline-divided responsive KPI tile grid (`ui/Stat`). */
import { css } from 'fw';

export interface KpiStripProps {
  children: JSX.Element;
  /** Minimum tile width before wrapping (default `160px`). */
  min?: string;
  label?: string;
  /** Flush region inside a parent panel without its own outer border. */
  flush?: boolean;
}

export default function KpiStrip(props: KpiStripProps) {
  return (
    <div class="kpi-strip" class:flush={props.flush} role="group" aria-label={props.label} style={{ '--kpi-min': props.min ?? '160px' }}>
      {props.children}
    </div>
  );
}

css`
  .kpi-strip {
    display: grid; grid-template-columns: var(--kpi-columns, repeat(auto-fit, minmax(min(100%, var(--kpi-min)), 1fr)));
    gap: 1px; background: var(--line-subtle); background-clip: padding-box;
    border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden;
  }
  .kpi-strip.flush { border: 0; border-radius: 0; grid-auto-rows: 1fr; }
  .kpi-strip > :global(*) { padding: var(--space-3) var(--space-4); background: var(--bg-panel); }
`;
