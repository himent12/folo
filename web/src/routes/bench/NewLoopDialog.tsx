// "New loop" dialog: start a self-improvement loop with live teacher threshold and label forecast.
import Info from '$icons/info';
import Repeat from '$icons/repeat';
import TriangleAlert from '$icons/triangle-alert';
import { bindable, computed, createUniqueId, css, effect, signal, tick, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Arch, Bench, BenchEntry, BenchLoop, BenchSelfLabeling, Dataset, LabelJob, Model, Split, StartBenchLoop } from '$lib/api/types';
import { archWithFamily, biggerArchInFamily, isFolo2Arch, V1_ARCHES } from '$lib/arch';
import { GENERATIONS_MAX } from '$lib/bench/rules';
import { conf, count, num } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Switch from '$lib/ui/Switch';
import { DialogFooter, useDialogForm, wholeInRange } from './dialogForm';
import { bestF1Conf, forecastText, labelForecast, labelsText, loopErrorField, loopPlanText, lowerConfidence, teacherEligibility } from './words';

export interface NewLoopDialogProps {
  open?: boolean;
  bench: Bench;
  models: readonly Model[] | undefined;
  datasets: readonly Dataset[] | undefined;
  jobs: readonly LabelJob[] | undefined;
  entries: readonly BenchEntry[];
  teacher?: string | null;
  onstarted: (loop: BenchLoop) => void;
}

const SPLIT_WORD: Record<Split, string> = { train: 'Train', val: 'Validation', test: 'Test' };
const POOL_OPTIONS: { value: 'dataset' | 'label_job'; label: string }[] = [
  { value: 'dataset', label: 'Dataset split' },
  { value: 'label_job', label: 'Labeling job' },
];
const GENERATION_OPTIONS = Array.from({ length: GENERATIONS_MAX }, (_, i) => ({ value: String(i + 1), label: String(i + 1) }));
type ServerField = 'epochs' | 'imgsz' | 'weights' | 'arch';

export default function NewLoopDialog(props: NewLoopDialogProps) {
  const open = bindable(props, 'open', false);
  const uid = createUniqueId();
  const form = useDialogForm();

  const teacherChoice = signal<string | null>(null);
  const datasetChoice = signal<string | null>(null);
  const jobChoice = signal<string | null>(null);
  const archChoice = signal<string | null>(null);
  const sizeChoice = signal<string | null>(null);
  const weightsChoice = signal('none');
  const poolKind = signal<'dataset' | 'label_job'>('dataset');
  const split = signal<Split>('train');
  const generations = signal('1');
  const epochs = signal('30');
  const ownThreshold = signal(true);
  const minConf = signal('');
  const unproposed = signal(false);
  const name = signal('');

  const eligible = (m: Model) => teacherEligibility(m, props.bench).ok;
  const ranked = computed(() => [...(props.models ?? [])].sort((a, b) => Number(eligible(b)) - Number(eligible(a)) || a.name.localeCompare(b.name)));
  const teacherOptions = computed(() =>
    ranked.get().map((m) => {
      const e = teacherEligibility(m, props.bench);
      return { value: m.id, label: e.ok ? m.name : `${m.name} · ${e.why}`, short: m.name, group: e.ok ? 'The benchmark’s classes, in its order' : 'Not eligible', disabled: !e.ok };
    }),
  );
  const teacherId = computed(() => teacherChoice.get() ?? props.teacher ?? ranked.get().find(eligible)?.id ?? '');
  const teacher = computed(() => props.models?.find((m) => m.id === teacherId.get()));

  effect(() => {
    if (!open.get()) return;
    untrack(() => {
      form.reset();
      teacherChoice.set(null);
      datasetChoice.set(null);
      jobChoice.set(null);
      archChoice.set(null);
      sizeChoice.set(null);
      weightsChoice.set('none');
      generations.set('1');
      epochs.set('30');
      ownThreshold.set(true);
      minConf.set('');
      unproposed.set(false);
      name.set('');
      poolKind.set('dataset');
      split.set('train');
    });
  });

  const teacherStudentArch = computed<Arch | ''>(() => {
    const ta = teacher.get()?.arch;
    return !ta ? '' : isFolo2Arch(ta) ? archWithFamily(ta, 'folo') : ta;
  });
  const arch = computed(() => archChoice.get() ?? teacherStudentArch.get());
  const imgsz = computed(() => sizeChoice.get() ?? (teacher.get() ? String(teacher.get()!.imgsz) : ''));
  const sameClasses = (classes: readonly string[]) =>
    classes.length === props.bench.classes.length && classes.every((c, i) => c.toLowerCase() === props.bench.classes[i]!.toLowerCase());
  const datasetOptions = computed(() =>
    [...(props.datasets ?? [])]
      .sort((a, b) => Number(sameClasses(b.classes)) - Number(sameClasses(a.classes)) || a.name.localeCompare(b.name))
      .map((d) => ({ value: d.id, label: d.name, group: sameClasses(d.classes) ? 'The benchmark’s classes' : 'Other datasets (their labels are not read anyway)' })),
  );
  const datasetId = computed(() => {
    const src = props.bench.source;
    const opts = datasetOptions.get();
    return datasetChoice.get() ?? (opts.find((o) => src.kind === 'dataset' && o.value === src.dataset_id) ?? opts[0])?.value ?? '';
  });
  const jobId = computed(() => jobChoice.get() ?? props.jobs?.[0]?.id ?? '');
  const dataset = computed(() => props.datasets?.find((d) => d.id === datasetId.get()));
  const job = computed(() => props.jobs?.find((j) => j.id === jobId.get()));
  const poolImages = computed(() => (poolKind.get() === 'dataset' ? (dataset.get()?.splits[split.get()] ?? null) : (job.get()?.counts.images ?? null)));
  const overlaps = computed(() => {
    const src = props.bench.source;
    return poolKind.get() === 'dataset'
      ? src.kind === 'dataset' && src.dataset_id === datasetId.get() && (src.split ?? 'val') === split.get()
      : src.kind === 'label_job' && src.job_id === jobId.get();
  });

  const ofTeacher = (e: BenchEntry) =>
    e.contestant.kind === 'model' && e.contestant.model_id === teacherId.get() && e.status === 'done' && e.fingerprint === props.bench.fingerprint;
  const teacherEntry = computed(() => props.entries.find((e) => ofTeacher(e) && !e.score?.partial));
  const readEntry = computed(() => teacherEntry.get() ?? props.entries.find(ofTeacher));
  const found = signal<{ entry: string; images: number; self: BenchSelfLabeling; bestConf: number | null } | null>(null);
  const entryReadFailed = signal(false);
  const readAttempt = signal(0);
  const benchId = computed(() => props.bench.id);
  const readId = computed(() => readEntry.get()?.id ?? null);

  effect(() => {
    void hub.epoch;
    void readAttempt.get();
    const id = readId.get();
    found.set(null);
    entryReadFailed.set(false);
    if (!open.get() || !id) return;
    let gone = false;
    hub.api.benchResult(benchId.get(), id).then(
      (r) => !gone && found.set({ entry: id, images: r.entry.images, self: r.self_labeling, bestConf: bestF1Conf(r.accuracy) }),
      () => !gone && entryReadFailed.set(true),
    );
    return () => (gone = true);
  });

  const needConf = computed(() => {
    const te = teacherEntry.get();
    const f = found.get();
    return !!te && f?.entry === te.id && f.self.threshold === null;
  });
  const readingThreshold = computed(() => open.get() && !!teacherEntry.get() && ownThreshold.get() && found.get()?.entry !== teacherEntry.get()!.id && !entryReadFailed.get());
  const thresholdReadFailed = computed(() => open.get() && !!teacherEntry.get() && ownThreshold.get() && entryReadFailed.get());
  const useOwn = computed(() => ownThreshold.get() && !needConf.get());
  const thresholdText = computed(() => {
    const te = teacherEntry.get();
    const f = found.get();
    return !te
      ? 'From the threshold its entry finds (that entry runs first). If it finds none, the loop stops after that entry unless you set a confidence.'
      : entryReadFailed.get()
        ? 'Could not read its entry’s threshold. Retry, or turn this off to set a confidence.'
        : !f || f.entry !== te.id
          ? 'From its entry’s threshold (reading its entry…).'
          : f.self.threshold !== null
            ? `From ${conf(f.self.threshold)}, where its entry keeps ${labelsText(f.self.labels)}, 90% right.`
            : 'Off: its entry found no threshold, and a loop never guesses one.';
  });
  const chosen = computed(() => {
    const m = minConf.get();
    return !useOwn.get() && m.trim() !== '' && Number(m) >= 0 && Number(m) <= 1 ? Number(m) : null;
  });
  const forecast = computed(() => {
    const f = found.get();
    return f && (useOwn.get() || chosen.get() !== null || needConf.get()) ? labelForecast(f.self, f.images, poolImages.get(), chosen.get()) : null;
  });
  const forecastWords = computed(() => (forecast.get() ? forecastText(forecast.get()!, poolImages.get()) : null));

  async function retryEntry() {
    readAttempt.set(readAttempt.peek() + 1);
    await tick();
    if (!form.isAlive() || !open.peek()) return;
    if (!document.activeElement || document.activeElement === document.body) {
      document.getElementById(`${uid}-form`)?.querySelector<HTMLElement>('.conf button, .conf input')?.focus({ preventScroll: true });
    }
  }

  effect(() => {
    if (!open.get() || !needConf.get()) return;
    void tick().then(() => {
      if (!form.isAlive() || !open.peek() || !needConf.peek()) return;
      const active = document.activeElement;
      const confSwitch = document.getElementById(`${uid}-form`)?.querySelector<HTMLElement>('.conf input[type="checkbox"]');
      if (!active || active === document.body || active === confSwitch) document.getElementById(`${uid}-conf`)?.focus({ preventScroll: true });
    });
  });

  async function lower() {
    const f = found.peek();
    if (!f) return;
    const from = forecast.peek()?.threshold ?? null;
    unproposed.set(f.bestConf === null);
    if (f.bestConf !== null) minConf.set((from !== null ? lowerConfidence(from, f.bestConf) : Math.max(0.05, Math.round(f.bestConf * 100) / 100)).toFixed(2));
    ownThreshold.set(false);
    await tick();
    if (form.isAlive() && open.peek()) document.getElementById(`${uid}-conf`)?.focus();
  }

  const archOptions = computed(() => {
    const ta = teacherStudentArch.get();
    const big = ta ? biggerArchInFamily(ta) : undefined;
    return V1_ARCHES.map((a) => ({ value: a, label: a === ta ? `${a} · the teacher’s size` : a === big ? `${a} · the next bigger model` : a }));
  });
  const weightOptions = computed(() => [
    { value: 'none', label: FROM_SCRATCH },
    ...(props.models ?? []).filter((m) => m.arch === arch.get() && sameClasses(m.classes)).map((m) => ({ value: m.id, label: m.id === teacherId.get() ? `${m.name} · the teacher’s weights` : m.name })),
  ]);
  const weights = computed(() => (weightOptions.get().some((o) => o.value === weightsChoice.get()) ? weightsChoice.get() : 'none'));

  const errs = computed(() => {
    const m = minConf.get();
    return {
      epochs: wholeInRange(epochs.get(), 1, 1000) ? null : 'A whole number from 1 to 1,000.',
      imgsz: wholeInRange(imgsz.get(), 32, 4096) && Number(imgsz.get()) % 32 === 0 ? null : 'A multiple of 32 from 32 to 4,096.',
      conf: useOwn.get()
        ? null
        : m.trim() === ''
          ? (needConf.get() ? 'Its entry found no threshold: choose the confidence its labels are kept from.' : 'Choose a confidence from 0 to 1.')
          : Number.isFinite(Number(m)) && Number(m) >= 0 && Number(m) <= 1
            ? null
            : 'From 0 to 1.',
      name: name.get().trim().length > 100 ? 'At most 100 characters.' : null,
    };
  });
  const liveErr = computed(() => form.showNow(epochs.get(), errs.get().epochs) ?? form.showNow(imgsz.get(), errs.get().imgsz) ?? form.showNow(minConf.get(), errs.get().conf));
  const missingWhy = computed(() => {
    const models = props.models;
    const t = teacher.get();
    const j = job.get();
    const base = !models
      ? 'Loading models'
      : !models.some(eligible)
        ? `No model of this server has ${props.bench.name}’s classes in its order`
        : !t
          ? 'Pick a teacher'
          : !eligible(t)
            ? 'That model cannot teach on this benchmark'
            : poolKind.get() === 'dataset'
              ? (!dataset.get() ? 'Pick a dataset' : !poolImages.get() ? `Its ${SPLIT_WORD[split.get()].toLowerCase()} split has no images` : null)
              : (!j ? (props.jobs && !props.jobs.length ? 'No labeling job on this server' : 'Pick a labeling job') : !j.counts.images ? 'That job has no images' : null);
    return (
      base ??
      (readingThreshold.get()
        ? 'Reading the teacher’s entry…'
        : thresholdReadFailed.get()
          ? 'Could not read the teacher’s entry: retry or set a confidence'
          : needConf.get() && chosen.get() === null
            ? 'Choose a confidence: its entry found no threshold'
            : null)
    );
  });
  const shownErr = computed(() => (form.touched.get() ? Object.values(errs.get()).find(Boolean) : (liveErr.get() ?? undefined)));
  const reason = computed(() => missingWhy.get() ?? (shownErr.get() ? 'Fix the fields first' : null));
  const summary = computed(() =>
    loopPlanText({
      generations: Number(generations.get()),
      epochs: wholeInRange(epochs.get(), 1, 100000) ? Number(epochs.get()) : 30,
      poolImages: poolImages.get() ?? null,
      teacherEntry: !!teacherEntry.get(),
    }),
  );

  const serverErr = signal<{ field: ServerField; message: string } | null>(null);
  const fieldErr = (f: ServerField) => (serverErr.get()?.field === f ? serverErr.get()!.message : null);
  effect(() => {
    void [epochs.get(), imgsz.get(), weights.get(), arch.get()];
    untrack(() => serverErr.set(null));
  });

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    form.touched.set(true);
    form.error.set(undefined);
    serverErr.set(null);
    const t = teacher.peek();
    if (Object.values(errs.peek()).some(Boolean) || reason.peek() || form.busy.peek() || !t) return;
    const w = weights.peek();
    const n = name.peek().trim();
    const body: StartBenchLoop = {
      teacher: t.id,
      pool: poolKind.peek() === 'dataset' ? { kind: 'dataset', dataset_id: datasetId.peek(), split: split.peek() } : { kind: 'label_job', job_id: jobId.peek() },
      generations: Number(generations.peek()),
      ...(useOwn.peek() ? {} : { min_confidence: Number(minConf.peek()) }),
      student: { arch: arch.peek() as Arch, epochs: Number(epochs.peek()), imgsz: Number(imgsz.peek()), ...(w !== 'none' ? { weights: w } : {}) },
      ...(n ? { name: n } : {}),
    };
    await form.run(() => hub.api.startBenchLoop(props.bench.id, body), {
      onSuccess: (loop, current) => {
        if (current) open.set(false);
        if (form.isAlive()) props.onstarted(loop);
      },
      onError: (err) => {
        const f = err instanceof ApiError ? loopErrorField(err, weights.peek() !== 'none') : null;
        if (f) serverErr.set({ field: f, message: (err as ApiError).message });
        else form.error.set(err);
      },
    });
  }

  const bind = <T,>(get: () => T, s: { set(v: NoInfer<T>): void }) => ({ get, set: (v: T) => s.set(v) });
  const splitOptions = computed(() => (['train', 'val', 'test'] as const).map((s) => ({ value: s, label: SPLIT_WORD[s], meta: dataset.get() ? num(dataset.get()!.splits[s]) : undefined })));
  const jobOptions = computed(() => (props.jobs ?? []).map((j) => ({ value: j.id, label: `${j.name} · ${count(j.counts.images, 'image')}`, short: j.name })));
  const teacherHint = computed(() => {
    const t = teacher.get();
    return t && eligible(t)
      ? `\`${t.arch}\` at ${num(t.imgsz)} px. ${teacherEntry.get() ? 'Its complete entry here is generation 0.' : 'It has no complete entry here yet: one runs first, as generation 0.'}`
      : 'A model whose classes are this benchmark’s, the same names in the same order: its labels are written by class index.';
  });
  const forecastState = computed(() => {
    const fc = forecast.get()!;
    return fc.from === 'none' ? 'none' : fc.starved ? (fc.stops ? 'stops' : 'starved') : 'ok';
  });

  return (
    <Dialog
      bind:open={open}
      onbeforeclose={() => !form.busy.peek()}
      size="lg"
      title="New loop"
      description={`Does a model’s own labeling train a better model? Each generation the model labels a pool of images by itself, a student trains on those labels alone, and ${props.bench.name} grades the student, the next generation’s teacher.`}
      footer={() => (
        <DialogFooter
          reason={reason.get()}
          busy={form.busy.get()}
          cancelDisabled={form.busy.get()}
          onCancel={() => !form.busy.peek() && open.set(false)}
          form={`${uid}-form`}
          icon={Repeat}
          submitLabel={forecast.get()?.starved && forecast.get()!.threshold !== null ? 'Start anyway' : 'Start loop'}
          left={() => (
            <>
              {missingWhy.get() ? (
                <p class="why" data-gate-why>{missingWhy.get()}</p>
              ) : forecast.get()?.starved ? (
                <p class="why warn-text num" role="status">
                  <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
                  {forecast.get()!.threshold === null
                    ? 'Without a confidence the loop would stop before labeling'
                    : forecast.get()!.stops
                      ? 'Its labels would be too few: the loop would stop at labeling'
                      : 'Its labels would be too few to train a student on'}
                </p>
              ) : (
                <p class="why s-text num" role="status">{summary.get()}</p>
              )}
            </>
          )}
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Teacher" for={`${uid}-teacher`} hint={teacherHint.get()}>
          <Select id={`${uid}-teacher`} bind:value={bind(() => teacherId.get(), teacherChoice)} disabled={!props.models?.length} options={teacherOptions.get()} />
        </Field>
        <fieldset class="group">
          <legend class="group-label">The pool it labels</legend>
          <Segmented label="Where the pool's images come from" bind:value={poolKind} options={POOL_OPTIONS} />
          {poolKind.get() === 'dataset' ? (
            <div class="row2">
              <Field label="Dataset" for={`${uid}-ds`}>
                <Select id={`${uid}-ds`} bind:value={bind(() => datasetId.get(), datasetChoice)} disabled={!props.datasets?.length} options={datasetOptions.get()} />
              </Field>
              <Field label="Split"><Segmented label="Split" bind:value={split} options={splitOptions.get()} /></Field>
            </div>
          ) : (
            <Field label="Labeling job" for={`${uid}-job`}>
              <Select id={`${uid}-job`} bind:value={bind(() => jobId.get(), jobChoice)} disabled={!props.jobs?.length} options={jobOptions.get()} />
            </Field>
          )}
          <p class="note">
            The pool’s own labels are never read: the teacher labels every image by itself. Images that are also in this benchmark are left out
            {overlaps.get() ? ', and this is the split the benchmark was made from: pick another' : ''}.
          </p>
        </fieldset>
        <Field label="Generations" hint="Each generation is one student: labeled by the one before, trained, benchmarked.">
          <Segmented label="Generations" bind:value={generations} options={GENERATION_OPTIONS} />
        </Field>
        <fieldset class="group">
          <legend class="group-label">The students</legend>
          <div class="row2">
            <Field label="Architecture" for={`${uid}-arch`} error={fieldErr('arch')}>
              <Select id={`${uid}-arch`} bind:value={bind(() => arch.get(), archChoice)} options={archOptions.get()} />
            </Field>
            <Field label="Starting weights" for={`${uid}-w`} error={fieldErr('weights')} hint={weights.get() === 'none' ? 'Trained from scratch on the teacher’s labels.' : undefined}>
              <Select id={`${uid}-w`} bind:value={bind(() => weights.get(), weightsChoice)} options={weightOptions.get()} />
            </Field>
            <Field label="Epochs" for={`${uid}-ep`} error={fieldErr('epochs') ?? form.showNow(epochs.get(), errs.get().epochs)}>
              <Input id={`${uid}-ep`} bind:value={epochs} inputmode="numeric" invalid={!!form.showNow(epochs.get(), errs.get().epochs)} />
            </Field>
            <Field label="Image size" for={`${uid}-sz`} error={fieldErr('imgsz') ?? form.showNow(imgsz.get(), errs.get().imgsz)} hint={teacher.get() ? `The teacher’s is ${teacher.get()!.imgsz} px.` : undefined}>
              <Input id={`${uid}-sz`} bind:value={bind(() => imgsz.get(), sizeChoice)} inputmode="numeric" suffix="px" invalid={!!form.showNow(imgsz.get(), errs.get().imgsz)} />
            </Field>
          </div>
        </fieldset>
        <div class="conf">
          <Switch
            label="Keep the teacher’s labels from its own threshold"
            bind:checked={bind(() => useOwn.get(), ownThreshold)}
            disabled={needConf.get()}
            hint={useOwn.get() || needConf.get() ? thresholdText.get() : 'Every teacher keeps its detections from the confidence below.'}
          />
          {!useOwn.get() ? (
            <Field
              label="Keep labels from confidence"
              for={`${uid}-conf`}
              error={form.showNow(minConf.get(), errs.get().conf)}
              hint={unproposed.get() && found.get()?.bestConf === null ? 'This teacher has no measured best confidence: set one yourself.' : needConf.get() ? 'Required for this teacher.' : undefined}
            >
              <div class="narrow">
                <Input id={`${uid}-conf`} bind:value={minConf} inputmode="decimal" placeholder="e.g. 0.30" invalid={!!form.showNow(minConf.get(), errs.get().conf)} />
              </div>
            </Field>
          ) : null}
          {thresholdReadFailed.get() ? (
            <div class="fc warn" role="alert">
              <span class="fc-icon" aria-hidden="true"><TriangleAlert size={16} strokeWidth={1.75} /></span>
              <div class="fc-body">
                <p class="fc-text">Could not read the teacher’s entry to check whether it found a threshold.</p>
                <div class="fc-act"><Button size="sm" onclick={retryEntry}>Retry</Button></div>
              </div>
            </div>
          ) : null}
          {forecast.get() && forecastWords.get() ? (
            <div class="fc" class:warn={forecast.get()!.starved} role={forecast.get()!.starved ? 'alert' : 'status'} data-forecast={forecastState.get()}>
              <span class="fc-icon" aria-hidden="true">
                {forecast.get()!.starved ? <TriangleAlert size={16} strokeWidth={1.75} /> : <Info size={16} strokeWidth={1.75} />}
              </span>
              <div class="fc-body">
                {forecastWords.get()!.title ? <p class="fc-title">{forecastWords.get()!.title}</p> : null}
                <p class="fc-text">
                  {forecastWords.get()!.text}
                  {forecastWords.get()!.remedy ? ` ${forecastWords.get()!.remedy}` : ''}
                  {!teacherEntry.get() ? ' Read from its entry on part of the benchmark; the loop runs a complete one first.' : ''}
                </p>
                {forecast.get()!.starved && useOwn.get() ? (
                  <div class="fc-act"><Button size="sm" onclick={lower}>Keep labels from a lower confidence</Button></div>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>
        <Field label="Name" for={`${uid}-name`} error={form.show(errs.get().name)} hint="Its datasets and runs are named after it: “<name> gen 1”.">
          <Input id={`${uid}-name`} bind:value={name} placeholder={teacher.get() ? `${teacher.get()!.name} loop` : 'Loop name'} autocomplete="off" invalid={!!form.show(errs.get().name)} />
        </Field>
        <p class="note">Its runs queue with the others, its entries with the other model entries. The datasets, runs and models it makes stay when the loop is deleted.</p>
        {form.error.get() ? <ErrorState error={form.error.get()} title="Could not start the loop" compact /> : null}
      </form>
    </Dialog>
  );
}

css`
  .form { display: grid; gap: var(--space-4); }
  .group legend { margin-bottom: var(--space-2); padding: 0; }
  .group { display: grid; gap: var(--space-3); min-width: 0; margin: 0; padding: 0; border: 0; }
  .group :global(.seg) { justify-self: start; }
  .row2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3) var(--space-4); align-items: start; }
  .narrow { max-width: 160px; }
  .note { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .conf { display: grid; gap: var(--space-3); }
  .s-text { color: var(--text-primary); }
  .why.warn-text { display: inline-flex; align-items: center; gap: var(--space-2); color: var(--text-primary); }
  .why.warn-text :global(svg) { flex-shrink: 0; color: var(--warning-solid); }
  .fc { display: grid; grid-template-columns: 16px minmax(0, 1fr); gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .fc-icon { display: grid; padding-top: 1px; color: var(--text-tertiary); }
  .fc.warn { padding: var(--space-3) var(--space-3) var(--space-3) calc(var(--space-3) - 2px); border: 1px solid var(--line-panel); border-left: 2px solid var(--warning-solid); border-radius: var(--radius-md); background: var(--bg-panel); }
  .fc.warn .fc-icon { color: var(--warning-solid); }
  .fc-body { display: grid; gap: var(--space-1); min-width: 0; }
  .fc-title { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); color: var(--text-primary); }
  .fc-act { margin-top: var(--space-2); }
  .why { margin-right: auto; align-self: center; font-size: var(--type-sm-size); color: var(--text-secondary); }
  @media (max-width: 767px) {
    .row2 { grid-template-columns: minmax(0, 1fr); }
    .why { flex-basis: 100%; }
  }
`;
