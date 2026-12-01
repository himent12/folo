// Context-routed action feedback: reports in an enclosing dialog's `DialogStatus` region, or falls back to the toaster.
import { getContext, setContext, signal } from 'fw';
import { errorDetail, toast, type ToastTone } from './toast';

export interface Notice {
  id: number;
  tone: ToastTone;
  title: string;
  detail?: string;
}

/** Common notification interface shared by `toast` and `DialogStatus`. */
export interface Notifier {
  success(title: string, detail?: string): unknown;
  info(title: string, detail?: string): unknown;
  error(err: unknown, title?: string): unknown;
}

/** Reactive latest notice for one dialog; persists until replaced, dismissed, or closed. */
export class DialogStatus implements Notifier {
  #notice = signal<Notice | null>(null);
  get notice(): Notice | null { return this.#notice.get(); }
  set notice(v: Notice | null) { this.#notice.set(v); }
  #id = 0;

  show(tone: ToastTone, title: string, detail?: string) { this.notice = { id: ++this.#id, tone, title, detail }; }
  success(title: string, detail?: string) { this.show('success', title, detail); }
  info(title: string, detail?: string) { this.show('info', title, detail); }
  error(err: unknown, title = 'Something went wrong') { this.show('error', title, errorDetail(err)); }
  clear() { this.notice = null; }
}

const KEY = Symbol('dialog-status');

/** Provides `status` as the feedback destination for descendant components. */
export function provideStatus(status: DialogStatus): DialogStatus {
  setContext(KEY, status);
  return status;
}

/** Returns the nearest dialog's `DialogStatus` or the page toaster (call at component init). */
export function feedback(): Notifier {
  return getContext<DialogStatus | undefined>(KEY) ?? toast;
}
