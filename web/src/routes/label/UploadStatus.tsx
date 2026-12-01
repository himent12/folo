/** Upload controller (`Uploads`) and inline progress/result/error status banner for a labeling job. */
import X from '$icons/x';
import { computed, createUniqueId, css, effect, Index, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { LiveLabelJob } from '$lib/api/liveLabel';
import type { LabelImagesAdded, SkippedImage } from '$lib/api/types';
import { UploadIncomplete, type UploadProgress } from '$lib/api/upload';
import { count, num } from '$lib/format';
import Button from '$lib/ui/Button';
import ErrorState from '$lib/ui/ErrorState';
import Meta from '$lib/ui/Meta';
import Progress from '$lib/ui/Progress';
import Spinner from '$lib/ui/Spinner';

const PLURAL: Record<string, string> = { 'the job already has this file': 'the job already has them' };

/** Summarizes why a server-folder import added nothing from its skipped file reasons. */
export function whyNothingAdded(skipped: readonly SkippedImage[]): string {
  const [first] = skipped;
  if (!first) return 'The folder has no images to add.';
  if (skipped.length === 1) return `${first.reason.charAt(0).toUpperCase() + first.reason.slice(1)}.`;
  const reasons = new Map<string, number>();
  for (const s of skipped) reasons.set(s.reason, (reasons.get(s.reason) ?? 0) + 1);
  return `${[...reasons].map(([r, n]) => `${count(n, 'file')}: ${n > 1 ? (PLURAL[r] ?? r) : r}`).join('; ')}.`;
}

export class Uploads {
  #progress = signal<UploadProgress | null>(null);
  #result = signal<LabelImagesAdded | null>(null);
  #error = signal<unknown>(undefined);

  constructor(readonly jobId: () => string, readonly live: LiveLabelJob) {}

  get progress(): UploadProgress | null { return this.#progress.get(); }
  set progress(v: UploadProgress | null) { this.#progress.set(v); }
  get result(): LabelImagesAdded | null { return this.#result.get(); }
  set result(v: LabelImagesAdded | null) { this.#result.set(v); }
  get error(): unknown { return this.#error.get(); }
  set error(v: unknown) { this.#error.set(v); }

  async files(files: File[]) {
    if (!files.length || this.#progress.peek()) return;
    this.error = undefined;
    this.result = null;
    this.progress = { sent: 0, total: files.length };
    try {
      await this.#apply(() => hub.api.addLabelImages(this.jobId(), files, (p) => (this.progress = p)));
    } catch (e) {
      this.error = e;
    } finally {
      this.progress = null;
    }
  }

  async folder(path: string): Promise<LabelImagesAdded | null> {
    this.error = undefined;
    this.result = null;
    await this.#apply(() => hub.api.importLabelImages(this.jobId(), path));
    const answer = this.#result.peek();
    if (answer && !answer.added.length) this.result = null;
    return answer;
  }

  dismiss() {
    this.result = null;
    this.error = undefined;
  }

  async #apply(call: () => Promise<LabelImagesAdded>) {
    const mark = this.live.mark();
    let answer: LabelImagesAdded | undefined;
    let incomplete: UploadIncomplete | undefined;
    await this.live.act(async () => {
      try {
        answer = await call();
      } catch (e) {
        if (!(e instanceof UploadIncomplete)) throw e;
        incomplete = e;
        answer = e.added;
      }
      return answer.job;
    });
    if (!answer) return;
    this.live.put(answer.added, mark);
    this.result = answer;
    if (incomplete) throw incomplete;
  }
}

export default function UploadStatus(props: { uploads: Uploads }) {
  const uid = createUniqueId();
  const open = signal(false);
  const result = computed(() => props.uploads.result);
  const incomplete = computed(() => (props.uploads.error instanceof UploadIncomplete ? props.uploads.error : null));
  effect(() => {
    void result.get();
    open.set(false);
  });

  const dismiss = () => <Button size="sm" onclick={() => props.uploads.dismiss()}>Dismiss</Button>;

  return (
    <>
      {props.uploads.progress ? (
        <div class="status" role="status">
          <p class="line num">
            <Spinner size={12} /> Uploading {num(props.uploads.progress!.sent)} of {num(props.uploads.progress!.total)}…
          </p>
          <Progress
            value={props.uploads.progress!.total ? props.uploads.progress!.sent / props.uploads.progress!.total : 0}
            tone="accent"
            label={`${props.uploads.progress!.sent} of ${props.uploads.progress!.total} files uploaded`}
          />
        </div>
      ) : props.uploads.error && !incomplete.get() ? (
        <ErrorState error={props.uploads.error} title="Could not upload the images" compact actions={dismiss} />
      ) : result.get() ? (
        <>
          <div class="status" role="status">
            <div class="head">
              <p class="line num">
                <Meta>
                  <span>{num(result.get()!.added.length)} added</span>
                  {result.get()!.skipped.length ? <span>{num(result.get()!.skipped.length)} skipped</span> : null}
                </Meta>
              </p>
              {result.get()!.skipped.length ? (
                <button type="button" class="more" aria-expanded={open.get()} aria-controls={`${uid}-skipped`} onclick={() => open.set(!open.get())}>
                  {open.get() ? 'Hide skipped' : 'Show skipped'}
                </button>
              ) : null}
              {!incomplete.get() ? (
                <span class="close">
                  <Button variant="ghost" size="sm" icon={X} aria-label="Dismiss" onclick={() => props.uploads.dismiss()} />
                </span>
              ) : null}
            </div>
            {result.get()!.skipped.length ? (
              <ul class="skipped scroll-shade" id={`${uid}-skipped`} hidden={!open.get()}>
                <Index each={result.get()!.skipped}>
                  {(s) => (
                    <li>
                      <span class="mono f">{s().file}</span>
                      <span class="r">{s().reason}</span>
                    </li>
                  )}
                </Index>
              </ul>
            ) : null}
          </div>
          {incomplete.get() ? (
            <ErrorState
              error={incomplete.get()!.cause}
              title={`${num(incomplete.get()!.unsent)} ${incomplete.get()!.unsent === 1 ? 'file was' : 'files were'} not sent`}
              compact
              actions={dismiss}
            />
          ) : null}
        </>
      ) : null}
    </>
  );
}

css`
  .status { display: grid; gap: var(--space-2); padding: var(--space-2) var(--space-3); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); }
  .head { display: flex; align-items: center; gap: var(--space-3); }
  .line { display: flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .close { margin-left: auto; }
  .more { font-size: var(--type-sm-size); color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .skipped { display: grid; gap: var(--space-1); max-height: 160px; overflow-y: auto; font-size: var(--type-sm-size); }
  .skipped[hidden] { display: none; }
  .skipped li { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: var(--space-3); }
  .f { overflow-wrap: anywhere; }
  .r { color: var(--text-secondary); }
  @media (pointer: coarse) { .more { min-height: 44px; } }
`;
