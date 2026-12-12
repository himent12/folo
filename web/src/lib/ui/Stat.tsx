/** Labelled KPI metric tile (`Stat`) and value formatter (`Figure`, `figureParts`). */
import { css, defaults, Dynamic, Index } from 'fw';
import Skeleton from './Skeleton';
import type { IconType } from './types';

type Part = { t: string; k: 'n' | 'u' | 'slash' };
const DURATION = /^~?\d+[hms]( \d+[hms])?$/;

/** Splits a KPI value into numeric figures, duration unit suffixes, or pair slashes. */
export function figureParts(value: string): Part[] {
  const pair = value.split(' / ');
  if (pair.length === 2) return [{ t: pair[0]!, k: 'n' }, { t: ' / ', k: 'slash' }, { t: pair[1]!, k: 'n' }];
  if (!DURATION.test(value)) return [{ t: value, k: 'n' }];
  const out: Part[] = [];
  for (const [, n, u] of value.matchAll(/([^hms]+)([hms])/g)) out.push({ t: n!, k: 'n' }, { t: u!, k: 'u' });
  return out;
}

/** Formatted KPI value with small tertiary unit suffixes. */
export function Figure(props: { value: string; unit?: string }) {
  return (
    <>
      <Index each={figureParts(props.value)}>{(p) => <>{p().k === 'n' ? p().t : <span class={p().k === 'u' ? 'unit dur' : 'slash'}>{p().t}</span>}</>}</Index>
      {props.unit ? <span class="unit">{props.unit}</span> : null}
    </>
  );
}

export interface StatProps { label: string; icon?: IconType; value: string; unit?: string; sub?: JSX.Element | string; size?: 'sm' | 'md' | 'lg'; loading?: boolean; }

export default function Stat(props: StatProps) {
  const p = defaults(props, { size: 'md', loading: false });
  return (
    <div class={`stat ${p.size}`}>
      <span class="label">{p.icon ? <Dynamic component={p.icon} size={14} strokeWidth={1.75} aria-hidden="true" /> : null}{p.label}</span>
      {p.loading ? (
        <>
          <span class="value ph"><Skeleton w={p.size === 'lg' ? '96px' : '64px'} h={p.size === 'lg' ? '28px' : p.size === 'sm' ? '12px' : '16px'} /></span>
          {p.sub ? <span class="sub ph"><Skeleton w="72px" h="10px" /></span> : null}
        </>
      ) : (
        <>
          <span class="value"><Figure value={p.value} unit={p.unit} /></span>
          {p.sub ? <span class="sub">{p.sub}</span> : null}
        </>
      )}
    </div>
  );
}

css`
  .stat { display: grid; align-content: start; gap: var(--space-1); min-width: 0; }
  .label { display: flex; gap: var(--space-1-5); align-items: center; font-weight: var(--weight-medium); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); white-space: nowrap; }
  .value { display: block; height: var(--type-2xl-line); font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .sm .value { height: var(--type-md-line); font-size: var(--type-md-size); line-height: var(--type-md-line); letter-spacing: var(--type-md-tracking); font-weight: var(--weight-medium); }
  .lg .value { height: var(--type-3xl-line); font-size: var(--type-3xl-size); line-height: var(--type-3xl-line); letter-spacing: var(--type-3xl-tracking); font-weight: var(--weight-semibold); }
  .ph { display: flex; align-items: center; }
  .sub.ph { height: var(--type-sm-line); }
  .unit { line-height: 1; margin-left: 4px; font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); letter-spacing: 0; }
  .unit.dur { margin-left: 1px; }
  .slash { line-height: 1; white-space: pre; font-size: var(--type-lg-size); font-weight: var(--weight-regular); color: var(--text-tertiary); letter-spacing: 0; }
  .sub { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
`;
