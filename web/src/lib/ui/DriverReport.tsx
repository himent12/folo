/** Collapsible verbatim server driver report with one-click clipboard copy. */
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import { computed, css, Index } from 'fw';
import Button from './Button';
import { feedback } from './feedback';
import { copyWithFeedback } from './internal';

export interface DriverReportProps {
  report: string;
}

export default function DriverReport(props: DriverReportProps) {
  const records = computed(() => props.report.split(/\r?\n/).filter((l) => l.trim() !== ''));
  const notify = feedback();

  return (
    <details class="report">
      <summary>
        <ChevronRight size={12} strokeWidth={2} aria-hidden="true" />
        Driver report
      </summary>
      <span class="copy-at">
        <Button size="sm" variant="ghost" icon={Copy} aria-label="Copy driver report" onclick={() => copyWithFeedback(notify, props.report, 'Driver report copied', 'Could not copy the driver report')}>
          Copy
        </Button>
      </span>
      <pre class="body" aria-label="Driver report">
        <Index each={records.get()}>{(r, i) => <>{i ? '\n' : null}<span class="rec">{r()}</span></>}</Index>
      </pre>
    </details>
  );
}

css`
  .report { --sum-h: var(--control-sm); position: relative; min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  summary { display: inline-flex; align-items: center; gap: var(--space-1); min-height: var(--sum-h); cursor: pointer; list-style: none; border-radius: var(--radius-sm); }
  summary::-webkit-details-marker { display: none; }
  summary:hover { color: var(--text-secondary); }
  summary :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .report[open] summary :global(svg) { transform: rotate(90deg); }
  .copy-at { position: absolute; top: 0; right: 0; display: flex; align-items: center; height: var(--sum-h); }
  .body {
    display: grid; gap: var(--space-3); margin-top: var(--space-2); padding: var(--space-3);
    border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-subtle);
    font-family: var(--font-mono); font-size: var(--type-sm-size); line-height: var(--type-sm-line);
    color: var(--text-secondary); white-space: normal; overflow-wrap: break-word;
  }
  .rec { display: block; white-space: pre-wrap; padding-left: 2ch; text-indent: -2ch; }
  @media (pointer: coarse) { .report { --sum-h: 44px; } }
`;
