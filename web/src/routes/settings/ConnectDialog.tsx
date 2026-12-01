/** Settings › Cloud › Connect dialog: dynamic provider credential form with strict secret isolation. */
import ExternalLink from '$icons/external-link';
import PlugZap from '$icons/plug-zap';
import { bindable, computed, createUniqueId, css, effect, For, onCleanup, signal, tick, untrack, type Signal } from 'fw';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { CloudConnection, CloudField, CloudProvider } from '$lib/api/types';
import { sentence } from '$lib/format';
import Button from '$lib/ui/Button';
import CodeText from '$lib/ui/CodeText';
import Dialog from '$lib/ui/Dialog';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field.tsx';
import Input from '$lib/ui/Input';
import Segmented from '$lib/ui/Segmented';
import { toast } from '$lib/ui/toast';
import { isHubConnecting } from './hubReset';

export interface ConnectDialogProps {
  open?: boolean;
  providers: CloudProvider[];
  /** Called with the new connection once committed on the server. */
  onconnected: (c: CloudConnection) => void;
}

const inSentence = (f: CloudField) => (/^[A-Z]{2}/.test(f.label) ? f.label : f.label.charAt(0).toLowerCase() + f.label.slice(1));
const noun = (f: CloudField) => f.label.toLowerCase().replace(/^api /, '');

/** Replaces a field's JSON key in server validation text with its human label. */
export const fieldMessage = (f: CloudField, message: string) => sentence(message.replace(`\`${f.key}\``, `the ${inSentence(f)}`), true);

export default function ConnectDialog(props: ConnectDialogProps) {
  const open = bindable(props, 'open', false);
  const uid = createUniqueId();
  const providerId = signal('');
  const values = signal<Record<string, string>>({});
  const name = signal('');
  const busy = signal(false);
  const fieldErrors = signal<Record<string, string>>({});
  const failure = signal<unknown>(undefined);

  const provider = computed(() => props.providers.find((p) => p.id === providerId.get()));
  effect(() => { if (!provider.get() && props.providers[0]) providerId.set(props.providers[0].id); });
  const firstSecret = computed(() => provider.get()?.fields.find((f) => f.secret));

  const valueOf = (key: string): Signal<string | undefined> => ({
    get: () => values.get()[key],
    peek: () => values.peek()[key],
    set: (v) => values.set({ ...values.peek(), [key]: (typeof v === 'function' ? v(values.peek()[key]) : v) as string }),
  });

  let alive = true;
  let submitSeq = 0;
  onCleanup(() => { alive = false; submitSeq++; });

  function reset() {
    submitSeq++;
    values.set({});
    name.set('');
    fieldErrors.set({});
    failure.set(undefined);
    busy.set(false);
  }
  effect(() => { if (!open.get()) untrack(reset); });

  const focusField = (key: string) => void tick().then(() => alive && document.getElementById(`${uid}-${key}`)?.focus());
  effect(() => { if (open.get()) untrack(() => provider.get()?.fields[0] && focusField(provider.get()!.fields[0]!.key)); });

  function showErrors(errs: Record<string, string>) {
    fieldErrors.set(errs);
    const first = provider.peek()?.fields.find((f) => f.key in errs);
    if (first) focusField(first.key);
  }

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    const p = provider.peek();
    if (!p || busy.peek() || isHubConnecting()) return;
    failure.set(undefined);
    const typed = values.peek();
    const missing = Object.fromEntries(p.fields.filter((f) => f.required && !typed[f.key]?.trim()).map((f) => [f.key, `Enter the ${inSentence(f)}.`]));
    showErrors(missing);
    if (Object.keys(missing).length) return;
    const seq = ++submitSeq;
    const epoch = hub.epoch;
    busy.set(true);
    try {
      const conn = await hub.api.connectCloud({
        provider: p.id,
        name: name.peek().trim(),
        values: Object.fromEntries(p.fields.map((f) => [f.key, typed[f.key]?.trim() ?? ''])),
      });
      if (!alive || isHubConnecting() || hub.epoch !== epoch) return;
      if (seq === submitSeq) open.set(false);
      toast.success(`Connected ${p.name}`);
      props.onconnected(conn);
    } catch (err) {
      if (!alive || seq !== submitSeq || isHubConnecting() || hub.epoch !== epoch) return;
      const field = err instanceof ApiError && err.code === 'invalid_body' ? p.fields.find((f) => err.message.includes(`\`${f.key}\``)) : undefined;
      const secret = firstSecret.peek();
      if (err instanceof ApiError && err.code === 'cloud_auth_failed' && secret)
        showErrors({ [secret.key]: typed[secret.key]?.trim() ? `${p.name} rejected this ${noun(secret)}.` : fieldMessage(secret, err.message) });
      else if (field && err instanceof ApiError) showErrors({ [field.key]: fieldMessage(field, err.message) });
      else failure.set(err);
    } finally {
      if (alive && seq === submitSeq) busy.set(false);
    }
  }

  return (
    <Dialog
      bind:open={open}
      title="Connect a cloud"
      description="Train on a rented GPU, or on another FOLO server of yours."
      footer={() => (
        <>
          <Button variant="ghost" onclick={() => open.set(false)}>Cancel</Button>
          <Button variant="primary" type="submit" form={`${uid}-form`} icon={PlugZap} loading={busy.get()} disabled={hub.mode === 'connecting'}>Connect</Button>
        </>
      )}
    >
      {provider.get() ? (
        <form id={`${uid}-form`} class="form" onsubmit={submit} novalidate autocomplete="off">
          {props.providers.length > 1 ? (
            <Field label="Provider" hint={provider.get()?.about}>
              <Segmented label="Provider" bind:value={providerId} onchange={reset} options={props.providers.map((p) => ({ value: p.id, label: p.name }))} />
            </Field>
          ) : (
            <p class="about"><CodeText text={provider.get()?.about ?? ''} /></p>
          )}
          <For each={provider.get()?.fields ?? []} key={(f) => `${provider.peek()?.id}/${f.key}`}>
            {(f) => (
              <Field
                label={f().label}
                for={`${uid}-${f().key}`}
                hint={f().help ?? undefined}
                optional={!f().required}
                error={fieldErrors.get()[f().key] ?? null}
                aside={() => (
                  <>
                    {f() === firstSecret.get() && provider.get()?.docs_url ? (
                      <a class="docs" href={provider.get()?.docs_url ?? undefined} target="_blank" rel="noreferrer">
                        Where to find it<ExternalLink size={12} strokeWidth={1.75} aria-hidden="true" />
                      </a>
                    ) : null}
                  </>
                )}
              >
                <Input
                  id={`${uid}-${f().key}`}
                  type={f().secret ? 'password' : 'text'}
                  class={f().secret ? '' : 'mono-input'}
                  bind:value={valueOf(f().key)}
                  placeholder={f().placeholder ?? undefined}
                  autocomplete="off"
                  spellcheck={false}
                  aria-required={f().required || undefined}
                  invalid={!!fieldErrors.get()[f().key]}
                  oninput={() => {
                    const key = f().key;
                    const errs = fieldErrors.peek();
                    if (!(key in errs)) return;
                    const next = { ...errs };
                    delete next[key];
                    fieldErrors.set(next);
                  }}
                />
              </Field>
            )}
          </For>
          <Field label="Name" for={`${uid}-name`} optional hint="How Settings and New run list this connection.">
            <Input id={`${uid}-name`} bind:value={name} placeholder={provider.get()?.name} autocomplete="off" spellcheck={false} />
          </Field>
          {failure.get() ? <ErrorState error={failure.get()} title="Could not connect" compact /> : null}
        </form>
      ) : null}
    </Dialog>
  );
}

css`
  .form { display: grid; gap: var(--space-4); }
  .form :global(.seg) { justify-self: start; }
  .about { max-inline-size: var(--measure); color: var(--text-secondary); }
  .form :global(.mono-input input) { font-family: var(--font-mono); font-size: var(--type-sm-size); }
  .form :global(.mono-input input::placeholder) { font-family: var(--font-sans); font-size: var(--type-base-size); }
  @media (pointer: coarse) {
    .form :global(.mono-input input), .form :global(.mono-input input::placeholder) { font-size: var(--type-lg-size); }
  }
  .docs { display: inline-flex; align-items: center; gap: var(--space-1); color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .docs:hover { text-decoration-color: var(--text-secondary); }
  @media (pointer: coarse) {
    .docs { min-height: 44px; }
  }
`;
