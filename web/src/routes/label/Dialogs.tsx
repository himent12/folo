/** Labeling job dialogs: `AddImagesDialog`, `DatasetDialog` (export YOLO dataset), and `JobDialog` (create/edit job). */
import ArrowLeft from '$icons/arrow-left';
import Database from '$icons/database';
import FolderOpen from '$icons/folder-open';
import Plus from '$icons/plus';
import Tags from '$icons/tags';
import Upload from '$icons/upload';
import X from '$icons/x';
import { bindable, computed, createUniqueId, css, effect, Index, MediaQuery, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import type { Dataset, LabelJob, SystemInfo, UpdateLabelJob } from '$lib/api/types';
import { classColor, media } from '$lib/design/tokens';
import { count, num } from '$lib/format';
import { CLASSES_MAX, classChangeError, classesError, folderPath, folderPathError, INSTRUCTIONS_MAX, JOB_NAME_MAX, LABEL_FEATURE } from '$lib/label';
import { href, router } from '$lib/router';
import { TOUCH_ONLY } from '$lib/shell/shortcuts';
import Button from '$lib/ui/Button';
import ClassChips, { addClasses } from '$lib/ui/ClassChips';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import { DialogStatus } from '$lib/ui/feedback';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Tabs from '$lib/ui/Tabs';
import TextArea from '$lib/ui/TextArea';
import { toast } from '$lib/ui/toast';
import Viewfinder from '$lib/ui/Viewfinder';
import { NAME_RE, suggestName, uniqueName } from '../datasets/AddDatasetDialog';
import { whyNothingAdded, type Uploads } from './UploadStatus';
import { images, leftOutText } from './words';

export const labelUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(LABEL_FEATURE) || (error instanceof ApiError && error.status === 501 && error.code === 'not_implemented') || (!!system && !hasFeature(system, LABEL_FEATURE));

export function Unsupported() {
  return (
    <Panel pad="none">
      <EmptyState icon={Tags} title="This server cannot label images"
        description="Labeling asks Claude Code, Codex or Antigravity on the server's machine, so it needs a current `folo serve` started without `--mock`."
        actions={() => <Button icon={ArrowLeft} href={href('/datasets')}>All datasets</Button>} />
    </Panel>
  );
}

function GatedFooter(p: {
  whyHint?: string | null; oncancel: () => void; submit?: { form: string; reason: string | null; loading: boolean; icon?: Parameters<typeof Button>[0]['icon']; label: string } | null;
}) {
  return (
    <>
      {p.whyHint ? <p class="why" data-gate-why>{p.whyHint}</p> : null}
      <Button variant="ghost" onclick={p.oncancel}>Cancel</Button>
      {p.submit ? (
        <Gate reason={p.submit.reason}>
          {(why) => <Button variant="primary" type="submit" form={p.submit!.form} icon={p.submit!.icon} loading={p.submit!.loading} disabled={!!why()} aria-describedby={why()}>{p.submit!.label}</Button>}
        </Gate>
      ) : null}
    </>
  );
}

// ---------- AddImagesDialog ----------
export function AddImagesDialog(props: { open?: boolean; tab?: 'upload' | 'folder'; uploads: Uploads; onbrowse: () => void }) {
  const open = bindable(props, 'open', false), tab = bindable(props, 'tab', 'upload' as 'upload' | 'folder'), uid = createUniqueId();
  const touch = new MediaQuery(TOUCH_ONLY, false), phone = new MediaQuery(media.phone, false);
  const path = signal(''), folder = computed(() => folderPath(path.get()));
  const tried = signal(false), pathError = computed(() => (tried.get() ? folderPathError(folder.get()) : null));
  const busy = signal(false), error = signal<unknown>(undefined), nothing = signal<string | null>(null), dragging = signal(false);

  effect(() => { if (!open.get()) { error.set(undefined); nothing.set(null); tried.set(false); busy.set(false); dragging.set(false); } });

  function drop(e: DragEvent) {
    e.preventDefault(); dragging.set(false);
    const files = [...(e.dataTransfer?.files ?? [])];
    if (files.length) { open.set(false); void props.uploads.files(files); }
  }
  async function submit(e: SubmitEvent) {
    e.preventDefault(); tried.set(true);
    if (!folder.peek() || pathError.peek() || busy.peek()) return;
    busy.set(true); error.set(undefined); nothing.set(null);
    try {
      const answer = await props.uploads.folder(folder.peek());
      if (answer && !answer.added.length) return void nothing.set(whyNothingAdded(answer.skipped));
      open.set(false); path.set('');
    } catch (err) { error.set(err); }
    finally { busy.set(false); }
  }

  return (
    <Dialog
      bind:open={open} title="Add images" description="They join the job as images to label. Duplicates and files that are not images are skipped."
      footer={() => (
        <GatedFooter
          whyHint={tab.get() === 'folder' && !folder.get() ? 'Enter a folder path' : null} oncancel={() => open.set(false)}
          submit={tab.get() === 'folder' ? { form: `${uid}-form`, reason: folder.get() ? null : 'Enter a folder path', loading: busy.get(), icon: FolderOpen, label: 'Add folder' } : null}
        />
      )}
    >
      <div class="tabs"><Tabs label="Where the images are" idPrefix={`${uid}-src`} tabs={[{ value: 'upload', label: 'Upload' }, { value: 'folder', label: 'Server folder' }]} bind:value={tab} /></div>
      <div id={`${uid}-src-panel`} class="panel" role="tabpanel" aria-labelledby={`${uid}-src-${tab.get()}`}>
        {tab.get() === 'upload' ? (
          <div class="drop" class:dragging={dragging.get()} ondragover={(e) => (e.preventDefault(), dragging.set(true))} ondragleave={() => dragging.set(false)} ondrop={drop}>
            <Viewfinder
              dragging={dragging.get()} title={touch.current || phone.current ? 'Choose images from this device' : 'Drop images here'}
              description={() => <>JPEG, PNG, BMP or WebP; large sets go up in parts.</>}
              actions={() => <Button variant="primary" icon={Upload} onclick={() => (open.set(false), props.onbrowse())}>{touch.current || phone.current ? 'Choose images' : 'Browse files'}</Button>}
            />
          </div>
        ) : (
          <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
            <Field label="Folder" for={`${uid}-path`} hint="On the machine running `folo serve`. Its images, in subfolders too, are read in place, never copied or changed." error={pathError.get()}>
              <Input id={`${uid}-path`} bind:value={path} placeholder="e.g. D:/photos/street" icon={FolderOpen} class="mono-input" autocomplete="off" spellcheck={false} />
            </Field>
            {error.get() ? <ErrorState error={error.get()} title="Could not add this folder" compact /> : null}
            {nothing.get() ? <div class="nothing" role="status"><p class="title">Nothing was added</p><p>{nothing.get()}</p></div> : null}
          </form>
        )}
      </div>
    </Dialog>
  );
}

// ---------- DatasetDialog ----------
export interface DatasetDialogProps { open?: boolean; job: LabelJob; oncreated: (ds: Dataset) => void }
const VAL_SHARES = [{ value: '0.1', label: '10%' }, { value: '0.2', label: '20%' }, { value: '0.3', label: '30%' }] as const;

export function DatasetDialog(props: DatasetDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId(), status = new DialogStatus();
  const name = signal(''), val = signal<'0.1' | '0.2' | '0.3'>('0.2');
  const busy = signal(false), touched = signal(false), taken = signal<ReadonlySet<string>>(new Set());
  let opening = 0, edited = false, lookup: Promise<void> = Promise.resolve();

  const jobId = computed(() => props.job.id);
  effect(() => {
    if (!open.get()) return;
    void jobId.get();
    untrack(() => {
      const job = props.job, first = NAME_RE.test(job.name) ? job.name : (suggestName(job.name) ?? '');
      name.set(first); val.set('0.2'); touched.set(false); busy.set(false); taken.set(new Set()); edited = false;
      const seq = ++opening;
      lookup = hub.api.datasets().then((list) => {
        if (seq !== opening || !open.peek()) return;
        const names = new Set(list.map((d) => d.name.toLowerCase()));
        taken.set(names);
        if (!edited && first) name.set(uniqueName(first, names));
      }, () => {});
    });
  });
  effect(() => () => { opening++; });

  const exists = computed(() => { const n = name.get().trim(); return n && taken.get().has(n.toLowerCase()) ? n : null; });
  const nameError = computed(() => { const n = name.get(); return !n.trim() ? 'Required.' : NAME_RE.test(n.trim()) ? null : 'Letters, digits, ".", "_" and "-" only (max 64).'; });
  const fixed = computed(() => (nameError.get() && name.get().trim() ? suggestName(name.get()) : null));
  const labeled = computed(() => props.job.counts.labeled), left = computed(() => props.job.counts.pending + props.job.counts.failed);
  const valImages = computed(() => Math.min(Math.max(0, labeled.get() - 1), Math.round(labeled.get() * Number(val.get()))));
  const reason = computed(() => (!name.get().trim() ? 'Enter a name' : touched.get() && nameError.get() ? 'Fix the name first' : null));

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (busy.peek()) return;
    busy.set(true); status.clear();
    const seq = opening;
    await lookup;
    if (seq !== opening) return;
    if (!open.peek()) return void busy.set(false);
    touched.set(true);
    if (nameError.peek()) return void busy.set(false);
    try {
      const ds = await hub.api.createLabelDataset(props.job.id, { name: name.peek().trim(), val_fraction: Number(val.peek()) });
      open.set(false); props.oncreated(ds);
    } catch (err) { status.error(err, 'Could not create the dataset'); }
    finally { busy.set(false); }
  }

  return (
    <Dialog
      bind:open={open} title="Create dataset" status={status}
      description="The labeled images become a YOLO dataset you can train on. The job stays, so you can keep labeling."
      footer={() => (
        <GatedFooter
          whyHint={!name.get().trim() ? 'Enter a name' : null} oncancel={() => open.set(false)}
          submit={{ form: `${uid}-form`, reason: reason.get(), loading: busy.get(), icon: Database, label: 'Create dataset' }}
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Name" for={`${uid}-name`} error={touched.get() ? nameError.get() : null} fix={touched.get() && fixed.get() ? { label: `Try ${fixed.get()}`, apply: () => ((edited = true), name.set(fixed.peek()!)) } : null}>
          <Input id={`${uid}-name`} bind:value={name} oninput={() => (edited = true)} autocomplete="off" spellcheck={false} invalid={touched.get() && !!nameError.get()} />
        </Field>
        {exists.get() ? <p class="facts" role="status">A dataset named {exists.get()} exists. This makes another one beside it; that one, and the runs trained on it, stay as they are.</p> : null}
        <Field label="Validation share" hint={`About ${images(labeled.get() - valImages.get())} to train on and ${images(valImages.get())} to check the model with.`}>
          <Segmented label="Validation share" bind:value={val} options={[...VAL_SHARES]} />
        </Field>
        <p class="facts">
          {images(labeled.get())} with labels, {num(props.job.counts.boxes)} {props.job.counts.boxes === 1 ? 'box' : 'boxes'}.
          {left.get() ? <> {images(left.get())} without labels {left.get() === 1 ? 'is' : 'are'} left out.</> : null}
        </p>
      </form>
    </Dialog>
  );
}

// ---------- JobDialog ----------
export interface JobDialogProps { open?: boolean; job?: LabelJob; hasBoxes?: boolean; onsave?: (change: UpdateLabelJob) => Promise<unknown> }
const FIX: Record<string, string> = { name: 'Fix the name first', classes: 'Fix the classes first', instructions: 'Shorten the instructions first' };
const sameList = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((x, i) => x === b[i]);

export function JobDialog(props: JobDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId();
  const editing = computed(() => !!props.job), hasBoxes = () => props.hasBoxes ?? false;
  const busy = signal(false), error = signal<unknown>(undefined), touched = signal(false), elsewhere = signal(false);
  const name = signal(''), classes = signal<string[]>([]), draft = signal(''), leftOut = signal<string[]>([]), instructions = signal('');
  let taken = { name: '', classes: [] as string[] }, created = true;

  const jobId = computed(() => props.job?.id);
  effect(() => {
    if (!open.get()) return;
    void jobId.get();
    untrack(() => {
      const job = props.job;
      if (!job) requestAnimationFrame(() => document.getElementById(`${uid}-name`)?.focus());
      if (!job && !created) { error.set(undefined); busy.set(false); return; }
      created = !!job; taken = { name: job?.name ?? '', classes: job ? [...job.classes] : [] };
      elsewhere.set(false); name.set(job?.name ?? ''); classes.set(job ? [...job.classes] : []);
      draft.set(''); leftOut.set([]); instructions.set(''); error.set(undefined); touched.set(false); busy.set(false);
    });
  });

  effect(() => {
    const job = props.job;
    if (!open.get() || !job) return;
    const jobName = job.name, jobClasses = job.classes;
    untrack(() => {
      if (jobName !== taken.name) { if (name.peek() === taken.name) name.set(jobName); else elsewhere.set(true); }
      if (!sameList(jobClasses, taken.classes)) { if (sameList(classes.peek(), taken.classes)) classes.set([...jobClasses]); else elsewhere.set(true); }
      taken = { name: jobName, classes: [...jobClasses] };
    });
  });

  const all = computed(() => (editing.get() ? classes.get().map((c) => c.trim()) : addClasses(classes.get(), draft.get(), CLASSES_MAX)));
  const errs = computed(() => {
    const n = name.get(), ins = instructions.get(), job = props.job;
    return {
      name: !n.trim() ? 'Required.' : n.trim().length > JOB_NAME_MAX ? `At most ${JOB_NAME_MAX} characters.` : null,
      classes: classesError(all.get()) ?? (job ? classChangeError(job.classes, all.get(), hasBoxes()) : null),
      instructions: ins.length > INSTRUCTIONS_MAX ? `At most ${num(INSTRUCTIONS_MAX)} characters (now ${num(ins.length)}).` : null,
    };
  });
  const show = (e: string | null) => (touched.get() ? e : null);
  const missing = computed(() => (!name.get().trim() ? 'Enter a name' : all.get().length === 0 ? 'Add at least one class' : null));
  const shownError = computed(() => (touched.get() ? Object.entries(errs.get()).find(([, e]) => e)?.[0] : undefined));
  const connecting = computed(() => hub.mode === 'connecting');
  const reason = computed(() => (connecting.get() ? 'Connecting to server' : (missing.get() ?? (shownError.get() ? FIX[shownError.get()!] : null))));

  async function submit(e: SubmitEvent) {
    e.preventDefault(); touched.set(true); error.set(undefined);
    if (Object.values(errs.peek()).some(Boolean) || busy.peek() || connecting.peek()) return;
    const epoch = hub.epoch; busy.set(true);
    try {
      if (props.job) {
        if (elsewhere.peek()) return;
        const change: UpdateLabelJob = {}, expect: NonNullable<UpdateLabelJob['expect']> = {};
        if (name.peek().trim() !== taken.name) { change.name = name.peek().trim(); expect.name = taken.name; }
        if (!sameList(all.peek(), taken.classes)) { change.classes = all.peek(); expect.classes = taken.classes; }
        if (change.name !== undefined || change.classes) await props.onsave?.({ ...change, expect });
        if (hub.epoch !== epoch || connecting.peek()) return;
        open.set(false);
      } else {
        const made = await hub.api.createLabelJob({ name: name.peek().trim(), classes: all.peek(), instructions: instructions.peek().trim() });
        if (hub.epoch !== epoch || connecting.peek()) return;
        created = true; open.set(false);
        toast.success('Labeling job created', `${made.name} · ${count(made.classes.length, 'class')}`);
        router.go(`/datasets/label/${made.id}`);
      }
    } catch (err) { if (hub.epoch === epoch && !connecting.peek()) error.set(err); }
    finally { busy.set(false); }
  }

  const classAt = (i: number) => ({ get: () => classes.get()[i] ?? '', set: (v: string) => classes.set(classes.peek().map((c, k) => (k === i ? v : c))) });

  return (
    <Dialog
      bind:open={open} title={editing.get() ? 'Edit job' : 'New labeling job'}
      description={editing.get() ? undefined : 'Name the job and list the classes to find. You’ll add images and choose an agent next.'}
      footer={() => (
        <GatedFooter
          whyHint={missing.get()} oncancel={() => open.set(false)}
          submit={{ form: `${uid}-form`, reason: elsewhere.get() ? 'Reopen to see the latest values' : reason.get() ?? null, loading: busy.get(), icon: editing.get() ? undefined : Plus, label: editing.get() ? 'Save' : 'Create job' }}
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Name" for={`${uid}-name`} error={show(errs.get().name)}>
          <Input id={`${uid}-name`} bind:value={name} placeholder="e.g. street-scenes" autocomplete="off" spellcheck={false} invalid={!!show(errs.get().name)} />
        </Field>
        {editing.get() ? (
          <Field label="Classes" error={show(errs.get().classes)} hint={hasBoxes() ? 'Images have boxes of these classes, so you can rename a class or add one, not remove one.' : 'Rename, add or remove classes.'}>
            <ul class="rows">
              <Index each={classes.get()}>
                {(c, i) => (
                  <li>
                    <span class="sw" style:background={classColor(i)}></span>
                    <Input bind:value={classAt(i)} aria-label={`Class ${i + 1}`} autocomplete="off" spellcheck={false} invalid={!!show(errs.get().classes)} />
                    {!hasBoxes() || i >= (props.job?.classes.length ?? 0) ? (
                      <Button variant="ghost" size="sm" icon={X} aria-label={`Remove ${c() || `class ${i + 1}`}`} onclick={() => classes.set(classes.peek().filter((__, k) => k !== i))} />
                    ) : null}
                  </li>
                )}
              </Index>
            </ul>
            <span class="add"><Button size="sm" icon={Plus} disabled={classes.get().length >= CLASSES_MAX} onclick={() => classes.set([...classes.peek(), ''])}>Add class</Button></span>
          </Field>
        ) : (
          <>
            <Field label="Classes" for={`${uid}-classes`} error={show(errs.get().classes)} hint={leftOut.get().length ? leftOutText(leftOut.get()) : `Press Enter or comma to add. Up to ${CLASSES_MAX}.`}>
              <ClassChips id={`${uid}-classes`} bind:classes={classes} bind:draft={draft} max={CLASSES_MAX} onleftout={(names) => leftOut.set(names)} placeholder="car, person, …" invalid={!!show(errs.get().classes)} />
            </Field>
            <Field label="Instructions for the agent" for={`${uid}-instructions`} error={show(errs.get().instructions)} hint="Optional. Specify what to include or ignore.">
              <TextArea id={`${uid}-instructions`} bind:value={instructions} rows={4} placeholder="e.g. Label every car and pedestrian, also partly hidden ones. Ignore reflections and posters." invalid={!!show(errs.get().instructions)} />
            </Field>
          </>
        )}
        {editing.get() && elsewhere.get() ? <p class="elsewhere" role="status">Changed elsewhere while you edited. Copy your edits, then reopen this dialog to review the latest values.</p> : null}
        {error.get() ? <ErrorState error={error.get()} title={editing.get() ? 'Could not save the job' : 'Could not create the job'} compact /> : null}
      </form>
    </Dialog>
  );
}

css`
  .tabs { margin: 0 calc(var(--space-5) * -1); padding: 0 var(--space-5); border-bottom: 1px solid var(--line-subtle); }
  .tabs :global(.tabs) { border-bottom: 0; }
  .panel { padding-top: var(--space-4); }
  .drop { display: grid; border-radius: var(--radius-lg); background: var(--bg-inset); --vf-pad: var(--space-6); }
  .drop.dragging { background: color-mix(in srgb, var(--bg-inset), var(--accent-solid) 6%); }
  .form { display: grid; gap: var(--space-4); }
  .form :global(.seg) { justify-self: start; }
  .form :global(.mono-input input) { font-family: var(--font-mono); font-size: var(--type-sm-size); }
  .form :global(.mono-input input::placeholder) { font-family: var(--font-sans); font-size: var(--type-base-size); color: var(--text-tertiary); }
  .nothing { padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
  .nothing .title { font-weight: var(--weight-medium); color: var(--text-primary); }
  .facts { color: var(--text-secondary); }
  .elsewhere, .why { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .rows { display: grid; gap: var(--space-2); }
  .rows li { display: grid; grid-template-columns: 8px minmax(0, 1fr) auto; align-items: center; gap: var(--space-2); }
  .sw { width: 8px; height: 8px; border-radius: 2px; }
  .add { justify-self: start; margin-top: var(--space-1); }
  .why { margin-right: auto; align-self: center; }
  @media (max-width: 767px) { .why { flex-basis: 100%; } }
`;
