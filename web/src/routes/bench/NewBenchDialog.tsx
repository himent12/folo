// "New benchmark" dialog (dataset, labeling job, or generated scenes) and "Edit name and description" dialog.
import Info from '$icons/info';
import Plus from '$icons/plus';
import Sparkles from '$icons/sparkles';
import TriangleAlert from '$icons/triangle-alert';
import { bindable, computed, createUniqueId, css, effect, signal, untrack, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Bench, CreateBench, Dataset, LabelJob, Split, SystemInfo } from '$lib/api/types';
import {
  BENCH_GENERATED_FEATURE, benchNameError, descriptionError, GENERATED_CLASSES_DEFAULT, GENERATED_CLASSES_MAX,
  GENERATED_IMAGES_DEFAULT, GENERATED_IMGSZ_DEFAULT, generatedShapeCollision, IMAGES_DEFAULT, IMAGES_MAX,
} from '$lib/bench/rules';
import { num } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { router } from '$lib/router';
import { parseSeed, seedArrows, seedError } from '$lib/seed';
import ClassChips, { addClasses, classesLeftOut } from '$lib/ui/ClassChips';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import TextArea from '$lib/ui/TextArea';
import { toast } from '$lib/ui/toast';
import { DialogFooter, useDialogForm, wholeInRange } from './dialogForm';
import { imagesText, unreviewedText } from './words';

const FIX: Record<string, string> = {
  name: 'Fix the name first', description: 'Shorten the description first', max: 'Fix the image limit first',
  genImages: 'Fix the scene count first', genClasses: 'Fix the classes first', genSeed: 'Fix the seed first',
};
const GEN_SIZES = ['320', '480', '640', '1024'] as const;
type GenSize = (typeof GEN_SIZES)[number];
const SPLIT_LABELS: Record<Split, [string, string]> = { val: ['Validation', 'validation'], test: ['Test', 'test'], train: ['Training', 'training'] };

async function countUnreviewed(id: string, s: AbortSignal): Promise<{ n: number; labeled: number } | null> {
  let n = 0, total: number | null = null;
  for (let offset = 0; ; ) {
    const page = await hub.api.labelImages(id, { status: 'labeled', offset, limit: 1000 }, s);
    if (total !== null && page.total !== total) return null;
    total = page.total;
    n += page.images.filter((i) => !i.reviewed).length;
    offset += page.images.length;
    if (!page.images.length || offset >= page.total) return offset >= page.total ? { n, labeled: page.total } : null;
  }
}

function NameDescFields(props: {
  uid: string; name: Signal<string>; description: Signal<string>;
  nameErr: string | null; descErr: string | null; descHint: string; rows: number;
  namePlaceholder?: string; descPlaceholder?: string;
}) {
  return (
    <>
      <Field label="Name" for={`${props.uid}-name`} error={props.nameErr}>
        <Input id={`${props.uid}-name`} bind:value={props.name} placeholder={props.namePlaceholder} autocomplete="off" invalid={!!props.nameErr} />
      </Field>
      <Field label="What the camera sees" for={`${props.uid}-desc`} error={props.descErr} hint={props.descHint}>
        <TextArea id={`${props.uid}-desc`} bind:value={props.description} rows={props.rows} placeholder={props.descPlaceholder} invalid={!!props.descErr} />
      </Field>
    </>
  );
}

export default function NewBenchDialog(props: { open?: boolean }) {
  const open = bindable(props, 'open', false), uid = createUniqueId(), form = useDialogForm();
  const noLabel = computed(() => hub.lacks(LABEL_FEATURE));
  const datasets = new Resource<Dataset[] | undefined>((s) => (open.get() ? hub.api.datasets(s) : Promise.resolve(undefined)));
  const jobs = new Resource<LabelJob[] | undefined>((s) => (open.get() && !noLabel.get() ? hub.api.labelJobs(s) : Promise.resolve(undefined)));
  const system = new Resource<SystemInfo | undefined>((s) => (open.get() && hub.features === null ? hub.api.system(s) : Promise.resolve(undefined)));
  const labelOff = computed(() => noLabel.get() || !!jobs.error);
  const generatedOff = computed(() => !(hub.features ?? system.data?.features ?? []).includes(BENCH_GENERATED_FEATURE));

  const name = signal(''), description = signal(''), kind = signal<'dataset' | 'label_job' | 'generated'>('dataset');
  const datasetId = signal(''), split = signal<Split>('val'), jobId = signal('');
  const maxText = signal(String(IMAGES_DEFAULT)), genImagesText = signal(String(GENERATED_IMAGES_DEFAULT));
  const genClasses = signal<string[]>([...GENERATED_CLASSES_DEFAULT]), genClassDraft = signal(''), genLeftOut = signal<string[]>([]);
  const genImgsz = signal<GenSize>(String(GENERATED_IMGSZ_DEFAULT) as GenSize), genSeed = signal('0'), varyAspect = signal(false);

  effect(() => {
    if (!open.get()) return;
    untrack(() => {
      form.reset(); name.set(''); description.set(''); kind.set('dataset'); maxText.set(String(IMAGES_DEFAULT));
      genImagesText.set(String(GENERATED_IMAGES_DEFAULT)); genClasses.set([...GENERATED_CLASSES_DEFAULT]);
      genClassDraft.set(''); genLeftOut.set([]); genImgsz.set(String(GENERATED_IMGSZ_DEFAULT) as GenSize);
      genSeed.set('0'); varyAspect.set(false); datasetId.set(''); jobId.set('');
    });
  });
  effect(() => {
    const list = datasets.data;
    if (!open.get() || !list?.length || datasetId.get()) return;
    untrack(() => {
      const d = list.find((x) => x.splits.val > 0) ?? list[0]!;
      datasetId.set(d.id);
      split.set(d.splits.val > 0 ? 'val' : d.splits.test > 0 ? 'test' : 'train');
    });
  });
  effect(() => {
    const list = jobs.data;
    if (!open.get() || !list?.length || jobId.get()) return;
    untrack(() => jobId.set((list.find((j) => j.counts.labeled > 0) ?? list[0]!).id));
  });

  const dataset = computed(() => datasets.data?.find((d) => d.id === datasetId.get()));
  const job = computed(() => jobs.data?.find((j) => j.id === jobId.get()));
  const unreviewed = new Resource(async (s): Promise<{ job: string; n: number; labeled: number } | null> => {
    const id = jobId.get();
    if (kind.get() !== 'label_job' || !id) return null;
    for (let attempt = 0; attempt < 3; attempt++) {
      const c = await countUnreviewed(id, s);
      if (c !== null) return { job: id, ...c };
    }
    return null;
  });
  const unreviewedHere = computed(() => { const u = unreviewed.data; return u && !unreviewed.loading && !unreviewed.error && u.job === jobId.get() && u.n ? u : null; });
  const sourceImages = computed(() => (kind.get() === 'dataset' ? (dataset.get()?.splits[split.get()] ?? 0) : kind.get() === 'label_job' ? (job.get()?.counts.labeled ?? 0) : 0));
  const max = computed(() => Number(maxText.get())), genImages = computed(() => Number(genImagesText.get()));
  const taken = computed(() => (Number.isInteger(max.get()) && max.get() >= 1 ? Math.min(max.get(), sourceImages.get()) : sourceImages.get()));

  const pendingLeftOut = computed(() => (genClassDraft.get().trim() ? classesLeftOut(genClasses.get(), genClassDraft.get(), GENERATED_CLASSES_MAX) : []));
  const effectiveGenClasses = computed(() => (genClassDraft.get().trim() ? addClasses(genClasses.get(), genClassDraft.get().trim(), GENERATED_CLASSES_MAX) : genClasses.get()));
  effect(() => { if (kind.get() !== 'generated' || genClasses.get().length < GENERATED_CLASSES_MAX) untrack(() => genLeftOut.peek().length && genLeftOut.set([])); });

  const rangeMsg = `A whole number from 1 to ${num(IMAGES_MAX)}.`;
  const errs = computed(() => {
    const base = { name: benchNameError(name.get()), description: descriptionError(description.get()) };
    if (kind.get() !== 'generated') return { ...base, max: wholeInRange(maxText.get(), 1, IMAGES_MAX) ? null : rangeMsg, genImages: null, genClasses: null, genSeed: null };
    const cls = effectiveGenClasses.get(), dropped = pendingLeftOut.get(), dup = generatedShapeCollision(cls);
    return {
      ...base, max: null,
      genImages: wholeInRange(genImagesText.get(), 1, IMAGES_MAX) ? null : rangeMsg,
      genClasses: dropped.length ? `At most ${GENERATED_CLASSES_MAX} classes: ${dropped.join(', ')} did not fit.` : !cls.length ? 'Add at least one class.' : dup ? `Two classes claim the built-in "${dup}" shape.` : null,
      genSeed: seedError(genSeed.get()),
    };
  });
  const maxError = computed(() => form.showNow(maxText.get(), errs.get().max));
  const genImagesError = computed(() => form.showNow(genImagesText.get(), errs.get().genImages));
  const genSeedError = computed(() => form.showNow(genSeed.get(), errs.get().genSeed));
  const genClassesError = computed(() => (form.touched.get() || pendingLeftOut.get().length || generatedShapeCollision(effectiveGenClasses.get()) ? errs.get().genClasses : null));
  const sourceWhy = computed(() => {
    const k = kind.get();
    if (k === 'generated') return generatedOff.get() ? 'This server does not support generated benchmarks' : null;
    if (k === 'dataset') return !datasets.data ? 'Loading datasets' : !dataset.get() ? 'Register a dataset first' : !sourceImages.get() ? 'Pick a split with images' : null;
    return labelOff.get() ? 'This server does not label images' : !jobs.data ? 'Loading labeling jobs' : !job.get() ? 'Make a labeling job first' : !sourceImages.get() ? 'Label some of its images first' : null;
  });
  const missing = computed(() => (!name.get().trim() ? 'Enter a name' : sourceWhy.get()));
  const shownError = computed(() =>
    form.touched.get()
      ? Object.entries(errs.get()).find(([, e]) => e)?.[0]
      : kind.get() === 'generated'
        ? (genClassesError.get() ? 'genClasses' : genImagesError.get() ? 'genImages' : genSeedError.get() ? 'genSeed' : undefined)
        : (maxError.get() ? 'max' : undefined),
  );
  const connecting = computed(() => hub.mode === 'connecting');
  const reason = computed(() => (connecting.get() ? 'Connecting to server' : (missing.get() ?? (shownError.get() ? (FIX[shownError.get()!] ?? null) : null))));

  const splitOptions = computed(() => {
    const ds = dataset.get();
    return (['val', 'test', 'train'] as const).map((s) => ({
      value: s, label: SPLIT_LABELS[s][0], meta: ds ? num(ds.splits[s]) : undefined,
      disabled: !!ds && ds.splits[s] === 0, tip: ds && ds.splits[s] === 0 ? `${ds.name} has no ${s} images` : undefined,
    }));
  });
  const jobOptions = computed(() => (jobs.data ?? []).map((j) => ({ value: j.id, label: `${j.name} · ${num(j.counts.labeled)} labeled`, short: j.name, disabled: j.counts.labeled === 0 })));
  const sampleHint = computed(() => {
    const src = sourceImages.get();
    return !src ? `At most ${num(IMAGES_MAX)}.` : taken.get() < src ? `A seeded sample of ${num(taken.get())} of its ${imagesText(src)}.` : `It takes all ${imagesText(src)}.`;
  });
  const sourceNote = computed<{ warn?: boolean; unreviewed?: boolean; text: string }>(() => {
    const k = kind.get();
    if (k === 'generated') return { text: 'Renders deterministic synthetic shape scenes directly into this benchmark without creating a dataset.' };
    if (k === 'dataset' && split.get() === 'train') return { warn: true, text: `A model trained on ${dataset.get()?.name ?? 'this dataset'}'s training split has seen these images: on them, a benchmark measures memory, not sight. Pick the validation or test split.` };
    if (k === 'label_job' && job.get() && unreviewedHere.get()) return { warn: true, unreviewed: true, text: unreviewedText(unreviewedHere.get()!.n, unreviewedHere.get()!.labeled) };
    if (k === 'label_job') return { text: 'Keep these images out of training: a model trained on a dataset made from this job has seen them.' };
    return { text: 'Keep these images out of training. A benchmark of a validation or test split stays honest while runs train on the training split.' };
  });

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    if (kind.peek() === 'generated' && genClassDraft.peek().trim()) {
      const leftOut = classesLeftOut(genClasses.peek(), genClassDraft.peek(), GENERATED_CLASSES_MAX);
      if (leftOut.length) { genLeftOut.set(leftOut); form.touched.set(true); return; }
      genClasses.set(addClasses(genClasses.peek(), genClassDraft.peek(), GENERATED_CLASSES_MAX));
      genClassDraft.set(''); genLeftOut.set([]);
    }
    form.touched.set(true); form.error.set(undefined);
    if (Object.values(errs.peek()).some(Boolean) || reason.peek() || form.busy.peek() || connecting.peek()) return;
    const startPath = router.location.path, k = kind.peek(), base = { name: name.peek().trim(), description: description.peek().trim() };
    const body: CreateBench = k === 'generated'
      ? { ...base, source: { kind: 'generated', images: genImages.peek(), classes: genClasses.peek(), imgsz: Number(genImgsz.peek()), seed: parseSeed(genSeed.peek()) ?? 0, vary_aspect: varyAspect.peek() } }
      : { ...base, source: k === 'dataset' ? { kind: 'dataset', dataset_id: datasetId.peek(), split: split.peek() } : { kind: 'label_job', job_id: jobId.peek() }, max_images: max.peek() };
    await form.run(() => hub.api.createBench(body), {
      guard: () => !connecting.peek(),
      onSuccess: (created, current) => {
        if (current) open.set(false);
        toast.success('Benchmark created', `${created.name} · ${imagesText(created.images)} · the default plan`);
        if (current && router.location.path === startPath) router.go(`/benchmarks/${created.id}`);
      },
    });
  }

  return (
    <Dialog
      bind:open={open}
      onbeforeclose={() => !form.busy.peek()}
      title="New benchmark"
      description="Choose a fixed set of labeled images. You can adjust the test conditions until you add the first entry."
      footer={() => (
        <DialogFooter
          why={missing.get()} reason={reason.get()} busy={form.busy.get()} cancelDisabled={form.busy.get()}
          onCancel={() => !form.busy.peek() && open.set(false)} form={`${uid}-form`}
          icon={kind.get() === 'generated' ? Sparkles : Plus} submitLabel="Create benchmark"
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <NameDescFields
          uid={uid} name={name} description={description}
          nameErr={form.show(errs.get().name)} descErr={form.show(errs.get().description)}
          descHint="Describe the camera position and challenges to help the agent plan realistic tests."
          rows={3} namePlaceholder="e.g. Pond fish"
          descPlaceholder="A camera over a garden pond, looking down through murky green water at koi and goldfish."
        />
        <div class="source">
          <Field label="Images from">
            <Segmented
              label="Images from"
              bind:value={kind}
              options={[
                { value: 'dataset', label: 'A dataset split' },
                { value: 'label_job', label: 'A labeling job', disabled: labelOff.get(), tip: labelOff.get() ? 'This server does not label images' : undefined },
                { value: 'generated', label: 'Generated scenes', disabled: generatedOff.get(), tip: generatedOff.get() ? 'This server does not support generated benchmarks' : undefined },
              ]}
            />
          </Field>
        </div>
        {kind.get() === 'dataset' ? (
          <>
            <div class="pair">
              <Field label="Dataset" for={`${uid}-ds`}>
                <Select id={`${uid}-ds`} bind:value={datasetId} disabled={!datasets.data?.length} options={(datasets.data ?? []).map((d) => ({ value: d.id, label: d.name }))} />
              </Field>
              <Field label="Split" hint={dataset.get() ? `${imagesText(sourceImages.get())} in the ${SPLIT_LABELS[split.get()][1]} split of ${dataset.get()!.name}.` : undefined}>
                <Segmented label="Split" bind:value={split} options={splitOptions.get()} />
              </Field>
            </div>
            {datasets.error && !datasets.data ? <ErrorState error={datasets.error} title="Could not load datasets" retry={() => datasets.refresh()} compact /> : null}
          </>
        ) : kind.get() === 'label_job' ? (
          <Field label="Labeling job" for={`${uid}-job`} hint={job.get() ? `Its ${imagesText(job.get()!.counts.labeled)} with labels; the others are left out.` : undefined}>
            <Select id={`${uid}-job`} bind:value={jobId} disabled={!jobs.data?.length} options={jobOptions.get()} />
          </Field>
        ) : (
          <>
            <Field
              label="Classes" for={`${uid}-gcls`} error={genClassesError.get()}
              hint={genLeftOut.get().length ? `At most ${GENERATED_CLASSES_MAX} classes: ${genLeftOut.get().join(', ')} left out.` : genClasses.get().length >= GENERATED_CLASSES_MAX ? `${GENERATED_CLASSES_MAX} of ${GENERATED_CLASSES_MAX}: one shape each.` : `Press Enter or comma to add. Up to ${GENERATED_CLASSES_MAX} distinct classes.`}
            >
              <ClassChips id={`${uid}-gcls`} bind:classes={genClasses} bind:draft={genClassDraft} max={GENERATED_CLASSES_MAX} placeholder="circle, square, …" invalid={!!genClassesError.get()} onleftout={(names) => genLeftOut.set(names)} />
            </Field>
            <div class="gen-row">
              <Field label="Scenes" for={`${uid}-gimg`} error={genImagesError.get()} hint={`1 to ${num(IMAGES_MAX)} scenes.`}>
                <Input id={`${uid}-gimg`} bind:value={genImagesText} inputmode="numeric" suffix="images" invalid={!!genImagesError.get()} />
              </Field>
              <Field label="Seed" for={`${uid}-gseed`} error={genSeedError.get()} hint="Same seed produces byte-identical scenes.">
                <Input id={`${uid}-gseed`} inputmode="numeric" bind:value={genSeed} onkeydown={seedArrows(genSeed)} invalid={!!genSeedError.get()} />
              </Field>
            </div>
            <Field label="Image size" hint={varyAspect.get() ? `Long side ${genImgsz.get()} px with mixed aspect ratios.` : `Square images, ${genImgsz.get()} × ${genImgsz.get()} px.`}>
              <Segmented label="Image size" bind:value={genImgsz} options={GEN_SIZES.map((s) => ({ value: s, label: s }))} />
            </Field>
            <label class="aspect-toggle">
              <input type="checkbox" bind:checked={varyAspect} />
              <span>Mix aspect ratios (1:1, 4:3, 3:4, 16:9, 3:2)</span>
            </label>
          </>
        )}
        {kind.get() !== 'generated' ? (
          <Field label="At most" for={`${uid}-max`} error={maxError.get()} hint={sampleHint.get()}>
            <Input id={`${uid}-max`} bind:value={maxText} inputmode="numeric" suffix="images" class="max" invalid={!!maxError.get()} />
          </Field>
        ) : null}
        <p class="note" class:warn={!!sourceNote.get().warn} data-unreviewed={sourceNote.get().unreviewed ? '' : undefined}>
          {sourceNote.get().warn ? <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" /> : <Info size={14} strokeWidth={1.75} aria-hidden="true" />}
          <span>{sourceNote.get().text}</span>
        </p>
        {form.error.get() ? <ErrorState error={form.error.get()} title="Could not create the benchmark" compact /> : null}
      </form>
    </Dialog>
  );
}

export interface EditBenchDialogProps {
  open?: boolean;
  bench: Bench;
  onsave: (change: { name: string; description: string }) => Promise<unknown>;
}

/** Edit benchmark name and camera description dialog. */
export function EditBenchDialog(props: EditBenchDialogProps) {
  const open = bindable(props, 'open', false), uid = createUniqueId(), form = useDialogForm();
  const name = signal(''), description = signal('');
  effect(() => {
    if (!open.get()) return;
    untrack(() => { form.reset(); name.set(props.bench.name); description.set(props.bench.description); });
  });
  const errs = computed(() => ({ name: benchNameError(name.get()), description: descriptionError(description.get()) }));
  const unchanged = computed(() => name.get().trim() === props.bench.name && description.get().trim() === props.bench.description.trim());
  const reason = computed(() =>
    !name.get().trim() ? 'Enter a name' : form.touched.get() && errs.get().name ? 'Fix the name first' : form.touched.get() && errs.get().description ? 'Shorten the description first' : unchanged.get() ? 'No changes yet' : null,
  );
  async function submit(e: SubmitEvent) {
    e.preventDefault();
    form.touched.set(true); form.error.set(undefined);
    if (errs.peek().name || errs.peek().description || form.busy.peek() || unchanged.peek()) return;
    await form.run(() => props.onsave({ name: name.peek().trim(), description: description.peek().trim() }), { onSuccess: (_r, current) => current && open.set(false) });
  }
  return (
    <Dialog
      bind:open={open} onbeforeclose={() => !form.busy.peek()} title="Edit name and description"
      footer={() => <DialogFooter why={reason.get()} reason={reason.get()} busy={form.busy.get()} cancelDisabled={form.busy.get()} onCancel={() => !form.busy.peek() && open.set(false)} form={`${uid}-form`} submitLabel="Save" />}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <NameDescFields
          uid={uid} name={name} description={description}
          nameErr={form.show(errs.get().name)} descErr={form.show(errs.get().description)}
          descHint="Where the camera is and what makes the job hard. An agent reads it when it designs the plan." rows={4}
        />
        {form.error.get() ? <ErrorState error={form.error.get()} title="Could not save the benchmark" compact /> : null}
      </form>
    </Dialog>
  );
}

css`
  .form { display: grid; gap: var(--space-4); }
  .form :global(.seg) { justify-self: start; }
  .source { min-width: 0; padding-top: var(--space-4); border-top: 1px solid var(--line-subtle); }
  .pair { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: var(--space-4); align-items: start; }
  .pair :global(.field:last-child .msg) { width: 0; min-width: 100%; }
  .form :global(.max) { max-width: 160px; }
  .gen-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); align-items: start; }
  .aspect-toggle { display: inline-flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); cursor: pointer; justify-self: start; }
  .aspect-toggle input { accent-color: var(--accent-solid); }
  .note { display: grid; grid-template-columns: 14px minmax(0, 1fr); gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .note :global(svg) { margin-top: 1px; color: var(--text-tertiary); }
  .note.warn :global(svg) { color: var(--warning-solid); }
  @media (max-width: 767px) {
    .pair, .gen-row { grid-template-columns: minmax(0, 1fr); }
  }
`;
