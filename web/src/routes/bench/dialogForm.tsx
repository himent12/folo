// Shared dialog form lifecycle, confirm dialog, live-region announcements, and gated footer for benchmark routes.
import { css, onCleanup, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { LabelAgent } from '$lib/api/types';
import Button, { type ButtonProps } from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import type { DialogStatus } from '$lib/ui/feedback';
import Gate from '$lib/ui/Gate';

/** True when `t` parses as an integer in `[lo, hi]`. */
export const wholeInRange = (t: string, lo: number, hi: number): boolean => {
  const n = Number(t);
  return t.trim() !== '' && Number.isInteger(n) && n >= lo && n <= hi;
};

/** Gate reason while coding agents are loading or none are installed on the server. */
export const agentMissingWhy = (agent: LabelAgent | undefined, agents: readonly LabelAgent[] | undefined): string | null =>
  agent ? null : agents ? 'Install Claude Code, Codex or Antigravity on the server’s machine' : 'Checking which agents are installed';

/** Managed submit/touched/error/busy state with stale-response and unmount guards. */
export function useDialogForm() {
  const busy = signal(false);
  const error = signal<unknown>(undefined);
  const touched = signal(false);
  let alive = true;
  let seq = 0;

  onCleanup(() => { alive = false; seq++; });
  const reset = () => { seq++; busy.set(false); error.set(undefined); touched.set(false); };
  const show = (e: string | null) => (touched.get() ? e : null);
  const showNow = (text: string, e: string | null) => (touched.get() || text.trim() ? e : null);
  const isAlive = () => alive;

  async function run<T>(
    task: () => Promise<T>,
    opts?: { onSuccess?: (result: T, current: boolean) => void; onError?: (err: unknown) => void; guard?: () => boolean },
  ): Promise<void> {
    const mySeq = ++seq;
    const epoch = hub.epoch;
    busy.set(true);
    try {
      const res = await task();
      if (hub.epoch !== epoch || opts?.guard?.() === false) return;
      opts?.onSuccess?.(res, alive && mySeq === seq);
    } catch (err) {
      if (!alive || mySeq !== seq || hub.epoch !== epoch || opts?.guard?.() === false) return;
      if (opts?.onError) opts.onError(err);
      else error.set(err);
    } finally {
      if (alive && mySeq === seq) busy.set(false);
    }
  }

  return { busy, error, touched, show, showNow, reset, isAlive, run };
}

/** Polite live-region announcement helper that re-triggers repeated messages cleanly. */
export function useAnnounce() {
  const liveNote = signal('');
  let alive = true;
  let seq = 0;
  onCleanup(() => { alive = false; seq++; });
  function announce(message: string) {
    const mySeq = ++seq;
    if (liveNote.peek() === message) {
      liveNote.set('');
      queueMicrotask(() => alive && mySeq === seq && liveNote.set(message));
    } else liveNote.set(message);
  }
  return { liveNote, announce, isAlive: () => alive };
}

export interface DialogFooterProps {
  why?: string | null;
  reason: string | null;
  busy?: boolean;
  cancelDisabled?: boolean;
  onCancel: () => void;
  form?: string;
  onSubmit?: () => void;
  icon?: ButtonProps['icon'];
  submitLabel: string;
  left?: () => unknown;
}

/** Standard dialog footer with optional status/gate message, Cancel button, and gated primary submit button. */
export function DialogFooter(props: DialogFooterProps) {
  return (
    <>
      {props.left ? props.left() : props.why ? <p class="why" data-gate-why>{props.why}</p> : null}
      <Button variant="ghost" disabled={props.cancelDisabled} onclick={props.onCancel}>Cancel</Button>
      <Gate reason={props.reason}>
        {(why) => (
          <Button
            variant="primary"
            type={props.form ? 'submit' : 'button'}
            form={props.form}
            icon={props.icon}
            loading={props.busy}
            disabled={!!why()}
            aria-describedby={why()}
            onclick={props.onSubmit}
          >
            {props.submitLabel}
          </Button>
        )}
      </Gate>
    </>
  );
}

export interface ConfirmDialogProps {
  open: boolean;
  busy: boolean;
  title: string;
  description: string;
  status: DialogStatus;
  cancelLabel?: string;
  confirmLabel: string;
  icon?: ButtonProps['icon'];
  reason?: string | null;
  onClose: () => void;
  onConfirm: () => void;
}

/** Destructive confirmation dialog with optional gate reason and busy-close guard. */
export function ConfirmDialog(props: ConfirmDialogProps) {
  return (
    <Dialog
      open={props.open}
      onclose={props.onClose}
      onbeforeclose={() => !props.busy}
      title={props.title}
      description={props.description}
      size="sm"
      status={props.status}
      footer={() => (
        <>
          {props.reason ? <p class="why" data-gate-why>{props.reason}</p> : null}
          <Button disabled={props.busy} onclick={() => !props.busy && props.onClose()}>{props.cancelLabel ?? 'Cancel'}</Button>
          {props.reason !== undefined ? (
            <Gate reason={props.reason}>
              {(why) => (
                <Button variant="destructive" icon={props.icon} loading={props.busy} disabled={!!why()} aria-describedby={why()} onclick={props.onConfirm}>
                  {props.confirmLabel}
                </Button>
              )}
            </Gate>
          ) : (
            <Button variant="destructive" icon={props.icon} loading={props.busy} onclick={props.onConfirm}>
              {props.confirmLabel}
            </Button>
          )}
        </>
      )}
    />
  );
}

css`
  .why { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 767px) {
    .why { flex-basis: 100%; }
  }
`;
