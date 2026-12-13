// "Add dataset" dialog (register a YOLO/COCO folder or generate synthetic shapes) plus dataset name/path helpers.
import FolderOpen from '$icons/folder-open';
import Sparkles from '$icons/sparkles';
import Tags from '$icons/tags';
import { bindable, computed, createUniqueId, css, effect, flush, onCleanup, signal, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import type { CreateDataset } from '$lib/api/types';
import { count, duration, num } from '$lib/format';
import { href, router } from '$lib/router';
import { parseSeed, seedArrows, seedError } from '$lib/seed';
import Button from '$lib/ui/Button';
import ClassChips, { addClasses } from '$lib/ui/ClassChips';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import { DialogStatus } from '$lib/ui/feedback';
import Field from '$lib/ui/Field.tsx';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Segmented from '$lib/ui/Segmented';
import Tabs from '$lib/ui/Tabs';
import { toast } from '$lib/ui/toast';
import { noTraining } from '../dataset/health';
import { datasetsChanged, generationEnded, generationStarted, pageLeaving, whenStaying } from './changes';
import { isUnlabeled } from './problem';

/** Allowed dataset identifier pattern (1–64 ASCII alphanumeric, `.`, `_`, `-`). */
export const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/** Nearest valid dataset name to `raw`, or null when nothing usable remains. */
export function suggestName(raw: string): string | null {
  const n = raw.trim().replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[^A-Za-z0-9]+/, '').slice(0, 64).replace(/[-._]+$/, '');
  return NAME_RE.test(n) ? n : null;
}

/** Trims surrounding whitespace and one matching pair of quotes (Windows "Copy as path"). */
export function cleanPath(raw: string): string {
  const t = raw.trim(), m = /^(["'])(.*)\1$/s.exec(t);
  return (m ? m[2]! : t).trim();
}

/** True for drive (`D:\`, `D:/`), UNC share (`\\host`), or absolute POSIX (`/`) paths. */
export const isFullPath = (path: string): boolean => /^([A-Za-z]:[\\/]|[\\/])/.test(path);

/** Derives a valid default dataset name from a folder, `data.yaml`, or COCO `annotations/*.json` path. */
export function nameFromPath(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  let last = parts.at(-1) ?? '';
  if (/\.(json|ya?ml)$/i.test(last)) {
    const dir = parts.at(-2);
    if (/\.ya?ml$/i.test(last) && dir) last = dir;
    else if (dir?.toLowerCase() === 'annotations' && parts.length > 2) last = parts.at(-3)!;
    else last = last.replace(/\.json$/i, '');
  }
  return suggestName(last.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/-{2,}/g, '-')) ?? '';
}

/** Returns `base`, or `base-2`, `base-3`, ... (case-insensitive, <= 64 chars) if already taken. */
export function uniqueName(base: string, taken: ReadonlySet<string>): string {
  if (!base || !taken.has(base.toLowerCase())) return base;
  for (let n = 2; ; n++) {
    const name = `${base.slice(0, 64 - String(n).length - 1)}-${n}`;
    if (!taken.has(name.toLowerCase())) return name;
  }
}

type Mode = 'folder' | 'synthetic';
type SynthImgsz = '320' | '480' | '640' | '1024';
const MAX_SHAPES = 8, MAX_IMAGES = 100_000, SYNTH_NAME = 'shapes-synth';
const FIX: Record<string, string> = {
  name: 'Fix the name first', path: 'Fix the folder path first',
  images: 'Fix the image count first', classes: 'Add at least one class', seed: 'Fix the seed first',
};
const FORMAT_OPTS: { value: CreateDataset['format']; label: string }[] = [
  { value: 'auto', label: 'Auto-detect' }, { value: 'yolo', label: 'YOLO' }, { value: 'coco', label: 'COCO' },
];
const IMGSZ_OPTS: { value: SynthImgsz; label: string }[] = (['320', '480', '640', '1024'] as const).map((value) => ({ value, label: value }));
const nameError = (v: string) => (!v.trim() ? 'Required.' : NAME_RE.test(v.trim()) ? null : 'Letters, digits, ".", "_" and "-" only (max 64).');
const nameFix = (v: string, set: (n: string) => void) => { const n = suggestName(v); return n && n !== v.trim() ? { label: `Try ${n}`, apply: () => set(n) } : null; };

/** Modal dialog for registering a server folder or generating a synthetic shapes dataset. */
export default function AddDatasetDialog(props: { open?: boolean; mode?: Mode; known?: readonly { id: string; name: string }[] }) {
  const open = bindable(props, 'open', false), mode = bindable(props, 'mode', 'folder' as Mode), uid = createUniqueId();
  const work = signal<{ what: string; since: number } | null>(null), busy = computed(() => !!work.get()), elapsed = signal(0);
  effect(() => {
    const w = work.get();
    if (!w) return;
    elapsed.set(0);
    const t = setInterval(() => elapsed.set((Date.now() - w.since) / 1000), 1000);
    return () => clearInterval(t);
  });

  let attached: { yes: boolean } | null = null, gone = false;
  const detach = () => { if (attached) attached.yes = false; attached = null; };
  onCleanup(() => { gone = true; detach(); });
  const showing = () => !gone && open.peek(), status = new DialogStatus();
  const error = signal<unknown>(undefined), touched = signal(false);
  const name = signal(''), path = signal(''), format = signal<CreateDataset['format']>('auto');
  const sName = signal(''), sImages = signal<number | null>(1000), classes = signal(['circle', 'square', 'triangle']);
  const classDraft = signal(''), imgsz = signal<SynthImgsz>('640'), seed = signal('0');

  const cleaned = computed(() => cleanPath(path.get())), fetched = signal<readonly { id: string; name: string }[] | null>(null);
  const connecting = () => hub.mode === 'connecting';
  effect(() => {
    const ep = hub.epoch;
    if (!open.get() || props.known || connecting()) return void fetched.set(null);
    let live = true;
    const ctrl = new AbortController();
    void hub.api.datasets(ctrl.signal).then((l) => live && hub.epoch === ep && fetched.set(l), () => {});
    return () => { live = false; ctrl.abort(); };
  });

  const taken = computed(() => new Set((props.known ?? fetched.get() ?? []).map((d) => d.name.toLowerCase())));
  const takenHint = (raw: string) => { const n = raw.trim(); return n && taken.get().has(n.toLowerCase()) ? `A dataset is already called ${n}. Another name tells them apart.` : undefined; };
  const derivedName = computed(() => uniqueName(nameFromPath(cleaned.get()), taken.get()));
  const folderName = computed(() => name.get().trim() || derivedName.get());
  const synthDefault = computed(() => uniqueName(SYNTH_NAME, taken.get()));
  const synthName = computed(() => sName.get().trim() || synthDefault.get());

  const errs = computed<Partial<Record<string, string | null>>>(() => {
    if (mode.get() === 'folder') {
      const n = folderName.get(), c = cleaned.get();
      return { name: n ? nameError(n) : null, path: !c ? 'Required: an absolute folder path on the server.' : isFullPath(c) ? null : 'Use the full path, such as D:/data/my-dataset.' };
    }
    const images = sImages.get();
    return {
      name: nameError(synthName.get()),
      images: images === null || !Number.isInteger(images) || images < 1 || images > MAX_IMAGES ? `A whole number from 1 to ${num(MAX_IMAGES)}.` : null,
      classes: classes.get().length === 0 ? 'Add at least one class.' : null,
      seed: seedError(seed.get()),
    };
  });
  const valid = computed(() => Object.values(errs.get()).every((e) => !e));
  const missing = computed(() => mode.get() === 'folder' ? (cleaned.get() ? null : 'Enter a folder path') : (classes.get().length || classDraft.get().trim() ? null : 'Add at least one class'));
  const show = (e: string | null | undefined) => (touched.get() ? (e ?? null) : null);
  const shownError = computed(() => (touched.get() ? Object.entries(errs.get()).find(([, e]) => e)?.[0] : undefined));
  const reason = computed(() => (connecting() ? 'Connecting to server' : (missing.get() ?? (shownError.get() ? (FIX[shownError.get()!] ?? null) : null))));

  const reset = () => { error.set(undefined); touched.set(false); };
  const onclose = () => {
    const w = work.peek();
    // page-level: the dialog has just closed; the toast tells the user the background work continues.
    if (w) toast.info(`Still ${w.what[0]!.toLowerCase()}${w.what.slice(1)}`, 'It goes on in the background. A note here will say when it is done.');
  };
  effect(() => { if (!open.get()) { reset(); detach(); } });

  function focusFirstInvalid() {
    const e = errs.peek();
    const order = mode.peek() === 'folder' ? [['path', 'path'], ['name', 'name']] : [['name', 'sname'], ['classes', 'classes'], ['images', 'images'], ['seed', 'seed']];
    const bad = order.find(([k]) => !!e[k!]), el = bad ? document.getElementById(`${uid}-${bad[1]}`) : null;
    if (el instanceof HTMLElement && el.isConnected && !el.hasAttribute('disabled')) { el.focus(); el.scrollIntoView?.({ block: 'nearest' }); }
  }

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (mode.get() === 'synthetic' && classDraft.get().trim()) { classes.set(addClasses(classes.get(), classDraft.get(), MAX_SHAPES)); classDraft.set(''); }
    touched.set(true); error.set(undefined);
    if (busy.get() || connecting()) return;
    if (!valid.get()) { flush(); return focusFirstInvalid(); }
    const m = mode.get(), epoch = hub.epoch, images = sImages.get() ?? 0, since = Date.now();
    const what = m === 'folder' ? `Reading ${folderName.get()}` : `Generating ${count(images, 'image')}`;
    work.set({ what, since });
    const mine = (attached = { yes: true }), here = () => mine.yes && showing();
    const ids = (props.known ?? fetched.peek() ?? []).map((d) => d.id);
    const gen = m === 'folder' ? { server: hub.server, name: folderName.get(), since, ids, path: cleaned.get(), what } : { server: hub.server, name: synthName.get(), since, ids, what };
    generationStarted(gen);
    const failTitle = m === 'folder' ? 'Could not register the folder' : 'Could not generate the dataset';
    const finish = () => { work.set(null); generationEnded(gen); };
    try {
      const before = m === 'folder' ? (props.known ?? fetched.peek() ?? (await hub.api.datasets().catch(() => []))) : [];
      if (hub.epoch !== epoch || connecting()) return finish();
      const ds = m === 'folder'
        ? await hub.api.createDataset({ ...(name.peek().trim() ? { name: name.peek().trim() } : {}), path: cleaned.get(), format: format.get() })
        : await hub.api.createSyntheticDataset({ name: synthName.get(), images, classes: classes.get(), imgsz: Number(imgsz.get()), seed: parseSeed(seed.get())! });
      finish();
      if (hub.epoch !== epoch || connecting()) return;
      const known = before.some((d) => d.id === ds.id);
      const title = known ? `Already registered as ${ds.name}` : m === 'folder' ? 'Dataset registered' : 'Synthetic dataset ready';
      const nt = noTraining(ds), detail = nt ? `${ds.name} · ${nt.where}, none to train on` : `${ds.name} · ${count(ds.splits.train + ds.splits.val + ds.splits.test, 'image')}`;
      if (!known) datasetsChanged();
      const notify = (sink: typeof toast | DialogStatus, d: string, go?: { label: string; run: () => void }) =>
        (known ? sink.info(title, d, go) : sink.success(title, d, go));
      if (!here()) {
        if (showing()) notify(status, known ? 'That folder is in the list.' : detail);
        else notify(toast, known ? 'That folder is in the list.' : detail, { label: 'Open', run: () => router.go(`/datasets/${ds.id}`) });
        return;
      }
      open.set(false);
      notify(toast, known ? 'That folder is in the list; opening it.' : detail);
      router.go(`/datasets/${ds.id}`);
    } catch (err) {
      const failed = () => {
        finish();
        if (hub.epoch !== epoch || connecting()) return;
        if (here()) error.set(err);
        else if (showing()) status.error(err, failTitle);
        else {
          // page-level: the dialog is closed so only the page toaster is visible.
          toast.error(err, failTitle);
        }
      };
      if (pageLeaving()) whenStaying(failed); else failed();
    }
  }

  const nameField = (id: string, sig: Signal<string>, effective: () => string, placeholder: () => string) => (
    <Field label="Name" for={id} error={show(errs.get().name)} fix={show(errs.get().name) ? nameFix(effective(), (n) => sig.set(n)) : null} hint={takenHint(sig.get())}>
      <Input id={id} bind:value={sig} placeholder={placeholder()} autocomplete="off" spellcheck={false} invalid={!!show(errs.get().name)} />
    </Field>
  );

  return (
    <Dialog bind:open={open} onclose={onclose} status={status} title="Add dataset" description="Register a folder the server can read, or generate a sample set of shapes to try FOLO." footer={() => (
      <>
        {work.get() ? <p class="why" role="status">{work.get()!.what}… <span class="num" aria-hidden="true">{duration(elapsed.get())}</span><span class="then"> Closing this does not stop it.</span></p>
          : missing.get() ? <p class="why" data-gate-why>{missing.get()}</p> : null}{' '}
        <Button variant="ghost" onclick={() => open.set(false)}>{busy.get() ? 'Close' : 'Cancel'}</Button>{' '}
        <Gate reason={reason.get()}>
          {(why) => <Button variant="primary" type="submit" form={`${uid}-form`} loading={busy.get()} disabled={!!why()} aria-describedby={why()} icon={mode.get() === 'synthetic' ? Sparkles : FolderOpen}>{mode.get() === 'folder' ? 'Register' : 'Generate'}</Button>}
        </Gate>
      </>
    )}>
      <div class="tabs" inert={busy.get()}>
        <Tabs label="How to add" idPrefix={`${uid}-mode`} tabs={[{ value: 'folder', label: 'Register folder' }, { value: 'synthetic', label: 'Generate sample set' }]} bind:value={mode} onchange={reset} />
      </div>{' '}
      <div id={`${uid}-mode-panel`} class="form" role="tabpanel" aria-labelledby={`${uid}-mode-${mode.get()}`}>
        <form id={`${uid}-form`} onsubmit={submit} novalidate>
          <fieldset class="panel" disabled={busy.get()}>
            {mode.get() === 'folder' ? (
              <>
                <Field label="Folder" for={`${uid}-path`} error={show(errs.get().path)} hint="Absolute path on the machine running `folo serve`. Files are never modified.">
                  <Input id={`${uid}-path`} bind:value={path} placeholder="e.g. D:/data/my-dataset" icon={FolderOpen} class="mono-input" autocomplete="off" spellcheck={false} invalid={!!show(errs.get().path)} />
                </Field>{' '}
                {nameField(`${uid}-name`, name, () => folderName.get(), () => derivedName.get() || 'my-dataset')}{' '}
                <Field label="Format" hint={format.get() === 'auto' ? 'Detects data.yaml (YOLO) or annotations/*.json (COCO).' : undefined}>
                  <Segmented label="Format" options={FORMAT_OPTS} bind:value={format} />
                </Field>
              </>
            ) : (
              <>
                {nameField(`${uid}-sname`, sName, () => synthName.get(), () => synthDefault.get())}{' '}
                <Field label="Classes" for={`${uid}-classes`} error={show(errs.get().classes)} hint={classes.get().length >= MAX_SHAPES ? `${MAX_SHAPES} of ${MAX_SHAPES}: one shape each, so no more fit.` : `Press Enter or comma to add. Up to ${MAX_SHAPES}, one shape each.`}>
                  <ClassChips id={`${uid}-classes`} bind:classes={classes} bind:draft={classDraft} max={MAX_SHAPES} placeholder="circle, square, …" />
                </Field>{' '}
                <div class="row">
                  <Field label="Images" for={`${uid}-images`} error={show(errs.get().images)}><Input id={`${uid}-images`} type="number" min={1} max={MAX_IMAGES} step={1} bind:value={sImages} invalid={!!show(errs.get().images)} /></Field>{' '}
                  <Field label="Seed" for={`${uid}-seed`} error={show(errs.get().seed)}><Input id={`${uid}-seed`} inputmode="numeric" bind:value={seed} onkeydown={seedArrows(seed)} invalid={!!show(errs.get().seed)} /></Field>
                </div>{' '}
                <Field label="Image size" hint={`Square images, ${imgsz.get()} × ${imgsz.get()} px. 80% train, 20% val.`}><Segmented label="Image size" options={IMGSZ_OPTS} bind:value={imgsz} /></Field>
              </>
            )}{' '}
            {error.get() ? (
              <ErrorState
                error={error.get()} title={mode.get() === 'folder' ? 'Could not register this folder' : 'Could not generate the dataset'} compact
                hint={isUnlabeled(error.get()) ? 'Label them first: an agent can draw the boxes in Label images.' : undefined}
                actions={isUnlabeled(error.get()) ? <Button size="sm" icon={Tags} href={href('/datasets/label')} onclick={() => open.set(false)}>Label images</Button> : undefined}
              />
            ) : null}
          </fieldset>
        </form>
      </div>
    </Dialog>
  );
}

css`
  .then { display: block; color: var(--text-tertiary); }
  .why { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 767px) { .why { flex-basis: 100%; } }
  .tabs { margin: 0 calc(var(--space-5) * -1); padding: 0 var(--space-5); border-bottom: 1px solid var(--line-subtle); }
  .tabs :global(.tabs) { border-bottom: 0; }
  .form { padding-top: var(--space-4); }
  .panel { display: grid; gap: var(--space-4); min-width: 0; margin: 0; padding: 0; border: 0; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-3); }
  .panel :global(.seg) { justify-self: start; }
  .panel :global(.mono-input input) { font-family: var(--font-mono); font-size: var(--type-sm-size); }
  .panel :global(.mono-input input::placeholder) { font-family: var(--font-sans); font-size: var(--type-base-size); color: var(--text-tertiary); }
`;
