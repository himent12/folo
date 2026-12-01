/** Run or job status badge (pill or plain table form) with shape-coded marks and cloud handover phases. */
import { computed, css } from 'fw';
import { hub } from '$lib/api/index';
import type { Run, RunStatus } from '$lib/api/types';
import { inHandover, phaseLabel } from '$lib/cloud';

const STATUS_LABEL: Record<RunStatus, string> = {
  queued: 'Queued',
  running: 'Running',
  stopping: 'Stopping',
  stopped: 'Stopped',
  completed: 'Completed',
  failed: 'Failed',
};

/** Subset of `Run` needed to derive status display and cloud handover phase. */
export type RunState = Pick<Run, 'status' | 'cloud'>;

/** Single-word status label for a run, returning its cloud phase during handover. */
export const statusWord = (run: RunState): string => (inHandover(run) ? phaseLabel(run.cloud.phase) : STATUS_LABEL[run.status]);

/** Non-run entity status pairing a run status mark with a custom label. */
export interface OwnStatus {
  status: RunStatus;
  label: string;
}

export type StatusBadgeProps = ({ run: RunState; state?: never } | { state: OwnStatus; run?: never }) & {
  size?: 'sm' | 'md';
  /** Dot and word without the pill, for table cells. */
  plain?: boolean;
  /** Dot alone (word still announced to assistive tech). */
  dotOnly?: boolean;
  /** Stale-source copy (e.g. "Last known: Running · 2m ago"); neutralizes tint and stops heartbeat. */
  lastKnown?: string;
};

const LIVE: ReadonlySet<RunStatus> = new Set(['queued', 'running', 'stopping']);

export default function StatusBadge(props: StatusBadgeProps) {
  const status = computed(() => (props.run ? props.run.status : props.state!.status));
  const word = computed(() => props.lastKnown ?? (props.run ? statusWord(props.run) : props.state!.label));
  const held = computed(() => !!props.lastKnown || (hub.offline && LIVE.has(status.get())));

  return (
    <span
      class={`badge ${status.get()} ${props.size ?? 'md'}`}
      class:plain={props.plain ?? false}
      class:alone={props.dotOnly ?? false}
      class:held={held.get()}
      title={held.get() && !props.lastKnown ? 'Last known status: the server is not answering' : undefined}
    >
      {status.get() === 'completed' ? (
        <svg class="mark" viewBox="0 0 8 8" aria-hidden="true"><path d="M1.2 4.3 3.2 6.2 6.8 1.9" /></svg>
      ) : status.get() === 'failed' ? (
        <svg class="mark" viewBox="0 0 8 8" aria-hidden="true"><path d="M1.8 1.8 6.2 6.2M6.2 1.8 1.8 6.2" /></svg>
      ) : (
        <span class="dot" aria-hidden="true"></span>
      )}
      {props.dotOnly ? <span class="sr-only">{word.get()}</span> : word.get()}
    </span>
  );
}

css`
  .badge {
    --c: var(--text-tertiary); --bg: var(--bg-active);
    display: inline-flex; align-items: center; gap: 6px; height: 20px; padding: 0 8px 0 6px;
    border-radius: var(--radius-sm); background: var(--bg); color: var(--c);
    font-size: var(--type-sm-size); font-weight: var(--weight-medium); line-height: 1; white-space: nowrap;
  }
  .sm { padding: 0 6px 0 4px; }
  .dot { width: 6px; height: 6px; margin: 0 1px; border-radius: 50%; background: currentColor; flex-shrink: 0; }
  .running { --c: var(--accent-text); --bg: var(--accent-muted); }
  .mark { width: 8px; height: 8px; flex-shrink: 0; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
  .plain .mark { stroke: var(--c); }
  .running .dot { position: relative; width: 4px; height: 4px; margin: 0 2px; background: var(--c); outline: 1px solid var(--c); outline-offset: 1px; }
  .running:not(.held) .dot::after {
    content: ''; position: absolute; inset: 0; border-radius: 50%; background: var(--c); pointer-events: none;
    will-change: transform, opacity; animation: status-badge-pulse 2.4s var(--ease-out) infinite;
  }
  @keyframes status-badge-pulse {
    0% { opacity: 0.55; transform: scale(1); }
    33%, 100% { opacity: 0; transform: scale(3); }
  }
  .completed { --c: var(--success-text); --bg: var(--success-muted); }
  .failed { --c: var(--danger-text); --bg: var(--danger-muted); }
  .stopping { --c: var(--warning-text); --bg: var(--warning-muted); }
  .queued { --c: var(--text-secondary); --bg: var(--bg-active); }
  .queued .dot { background: none; box-shadow: inset 0 0 0 1.5px currentColor; }
  .stopped .dot { border-radius: 1.5px; }
  .plain {
    align-items: flex-start; white-space: normal; height: auto; padding: 0; line-height: inherit;
    vertical-align: top; background: none; color: var(--text-primary); font-size: inherit; font-weight: var(--weight-regular);
  }
  .plain:is(.queued, .stopped, .held) { color: var(--text-secondary); }
  .plain .dot { background: var(--c); }
  .plain:not(.alone) .dot { margin-top: calc((1lh - 6px) / 2); }
  .plain:not(.alone) .mark { margin-top: calc((1lh - 8px) / 2); }
  .plain.running:not(.alone) .dot { margin-top: calc((1lh - 4px) / 2); }
  .plain.queued .dot { background: none; box-shadow: inset 0 0 0 1.5px var(--c); }
  .held { --c: var(--text-secondary); --bg: var(--bg-active); }
  @media (prefers-reduced-motion: reduce) {
    .running:not(.held) .dot::after { content: none; animation: none; will-change: auto; }
  }
`;
