// Context-routed action feedback: reports in an enclosing dialog's `DialogStatus` region, or falls back to the toaster.
import { getContext, setContext, signal } from 'fw';
import { errorDetail, toast, type ToastTone } from './toast';

export interface Notice { id: number; tone: ToastTone; title: string; detail?: string; }
export interface Notifier { success(title: string, detail?: string): unknown; info(title: string, detail?: string): unknown; error(err: unknown, title?: string): unknown; }

export class DialogStatus implements Notifier {
  #notice = signal<Notice | null>(null);
  #id = 0;
  get notice(): Notice | null { return this.#notice.get(); }
  set notice(v: Notice | null) { this.#notice.set(v); }
  show(tone: ToastTone, title: string, detail?: string) { this.notice = { id: ++this.#id, tone, title, detail }; }
  success(title: string, detail?: string) { this.show('success', title, detail); }
  info(title: string, detail?: string) { this.show('info', title, detail); }
  error(err: unknown, title = 'Something went wrong') { this.show('error', title, errorDetail(err)); }
  clear() { this.notice = null; }
}

const KEY = Symbol('dialog-status');
export const provideStatus = (status: DialogStatus): DialogStatus => (setContext(KEY, status), status);
export const feedback = (): Notifier => getContext<DialogStatus | undefined>(KEY) ?? toast;
