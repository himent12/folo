// Edit benchmark name and camera description dialog.
import { bindable, computed, createUniqueId, css, effect, signal, untrack } from 'fw';
import type { Bench } from '$lib/api/types';
import { benchNameError, descriptionError } from '$lib/bench/rules';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import TextArea from '$lib/ui/TextArea';
import { DialogFooter, useDialogForm } from './dialogForm';

export interface EditBenchDialogProps {
  open?: boolean;
  bench: Bench;
  onsave: (change: { name: string; description: string }) => Promise<unknown>;
}

export default function EditBenchDialog(props: EditBenchDialogProps) {
  const open = bindable(props, 'open', false);
  const uid = createUniqueId();
  const name = signal('');
  const description = signal('');
  const form = useDialogForm();

  effect(() => {
    if (!open.get()) return;
    untrack(() => {
      form.reset();
      name.set(props.bench.name);
      description.set(props.bench.description);
    });
  });

  const errs = computed(() => ({ name: benchNameError(name.get()), description: descriptionError(description.get()) }));
  const unchanged = computed(() => name.get().trim() === props.bench.name && description.get().trim() === props.bench.description.trim());
  const reason = computed(() =>
    !name.get().trim()
      ? 'Enter a name'
      : form.touched.get() && errs.get().name
        ? 'Fix the name first'
        : form.touched.get() && errs.get().description
          ? 'Shorten the description first'
          : unchanged.get()
            ? 'No changes yet'
            : null,
  );

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    form.touched.set(true);
    form.error.set(undefined);
    const ers = errs.peek();
    if (ers.name || ers.description || form.busy.peek() || unchanged.peek()) return;
    await form.run(
      () => props.onsave({ name: name.peek().trim(), description: description.peek().trim() }),
      { onSuccess: (_res, current) => current && open.set(false) },
    );
  }

  return (
    <Dialog
      bind:open={open}
      onbeforeclose={() => !form.busy.peek()}
      title="Edit name and description"
      footer={() => (
        <DialogFooter
          why={reason.get()}
          reason={reason.get()}
          busy={form.busy.get()}
          cancelDisabled={form.busy.get()}
          onCancel={() => !form.busy.peek() && open.set(false)}
          form={`${uid}-form`}
          submitLabel="Save"
        />
      )}
    >
      <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate>
        <Field label="Name" for={`${uid}-name`} error={form.show(errs.get().name)}>
          <Input id={`${uid}-name`} bind:value={name} autocomplete="off" invalid={!!form.show(errs.get().name)} />
        </Field>
        <Field
          label="What the camera sees"
          for={`${uid}-desc`}
          error={form.show(errs.get().description)}
          hint="Where the camera is and what makes the job hard. An agent reads it when it designs the plan."
        >
          <TextArea id={`${uid}-desc`} bind:value={description} rows={4} invalid={!!form.show(errs.get().description)} />
        </Field>
        {form.error.get() ? <ErrorState error={form.error.get()} title="Could not save the benchmark" compact /> : null}
      </form>
    </Dialog>
  );
}

css`
  .form { display: grid; gap: var(--space-4); }
`;
