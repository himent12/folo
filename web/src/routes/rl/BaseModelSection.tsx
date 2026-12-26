// Step 1 of RL Studio: pick any FOLO base train (Vision Detector, World Model, Omni, RL Policy) or register a `.folo` checkpoint.
import Box from '$icons/box';
import Check from '$icons/check';
import ChevronDown from '$icons/chevron-down';
import FolderOpen from '$icons/folder-open';
import Plus from '$icons/plus';
import { computed, css, For, Index, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { RlBaseModel, RlBaseModelKind } from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import { bytes, num } from '$lib/format';
import { prefs } from '$lib/prefs';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Field from '$lib/ui/Field';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import { rovingKey, rovingTarget } from '$lib/ui/internal';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import { toast } from '$lib/ui/toast';
import { BASE_KIND_LABEL, BASE_KIND_TONE, formatActionSpace, transferSummaryCopy } from './state';

type KindFilter = 'all' | RlBaseModelKind;

const KIND_OPTIONS: { value: KindFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'detect', label: 'Vision' },
  { value: 'world', label: 'World' },
  { value: 'omni', label: 'Omni' },
  { value: 'omni-rl', label: 'RL Policy' },
];

export default function BaseModelSection(props: {
  models: RlBaseModel[];
  loading: boolean;
  error: unknown;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onRegistered: (model: RlBaseModel) => void;
  onRetry: () => void;
}) {
  const filter = signal<KindFilter>('all');
  const regOpen = signal(false);
  const regPath = signal('');
  const regName = signal('');
  const regVae = signal('');
  const regBusy = signal(false);
  const regErr = signal<unknown>(null);

  const visible = computed(() => {
    const f = filter.get();
    return f === 'all' ? props.models : props.models.filter((m) => m.kind === f);
  });
  const selected = computed(() => props.models.find((m) => m.id === props.selectedId) ?? null);
  const choices = computed(() => visible.get().map(({ id }) => ({ value: id })));
  const tabTarget = computed(() => rovingTarget(choices.get(), props.selectedId ?? ''));
  const onModelKey = (e: KeyboardEvent) => {
    if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    rovingKey(e, e.currentTarget as HTMLElement, '[data-base-model]', choices.get(), props.selectedId ?? '', props.onSelect, true);
  };

  async function submitRegister(e: Event) {
    e.preventDefault();
    const path = regPath.peek().trim();
    if (!path || regBusy.peek()) return;
    regBusy.set(true);
    regErr.set(null);
    try {
      const model = await hub.api.registerRlBaseModel({
        path,
        name: regName.peek().trim() || null,
        vae_path: regVae.peek().trim() || null,
      });
      regPath.set('');
      regName.set('');
      regVae.set('');
      regOpen.set(false);
      props.onRegistered(model);
      toast.success('Checkpoint registered', `${model.name} is ready for RL.`);
    } catch (err) {
      regErr.set(err);
    } finally {
      regBusy.set(false);
    }
  }

  return (
    <Panel
      title="1. Choose base model"
      meta={selected.get() ? `Selected: ${selected.get()!.name}` : `${num(props.models.length)} available`}
      actions={() => (
        <Button size="sm" variant="ghost" icon={regOpen.get() ? ChevronDown : Plus} onclick={() => regOpen.set(!regOpen.get())}>
          Register .folo checkpoint
        </Button>
      )}
    >
      <div class="base-wrap">
        {regOpen.get() ? (
          <form class="reg-form" onsubmit={(e) => void submitRegister(e)}>
            <div class="reg-grid">
              <Field label="Checkpoint path (.folo)" for="rl-reg-path" hint="Server-local path to any FOLO detect, world, or omni .folo weights file.">
                <Input id="rl-reg-path" bind:value={regPath} placeholder="D:/folo/models/my-model.folo" required />
              </Field>
              <Field label="Display name" for="rl-reg-name" hint="Optional; defaults to file name.">
                <Input id="rl-reg-name" bind:value={regName} placeholder="my-omni-base" />
              </Field>
              <Field label="Spatial VAE path" for="rl-reg-vae" hint="Optional; for latent-space world/omni checkpoints.">
                <Input id="rl-reg-vae" bind:value={regVae} placeholder="D:/folo/models/vae.folo" />
              </Field>
            </div>
            {regErr.get() ? <ErrorState error={regErr.get()} title="Could not register checkpoint" compact /> : null}
            <div class="reg-acts">
              <Button size="sm" variant="primary" icon={FolderOpen} type="submit" loading={regBusy.get()} disabled={!regPath.get().trim()}>
                Register checkpoint
              </Button>
              <Button size="sm" variant="ghost" onclick={() => regOpen.set(false)}>Cancel</Button>
            </div>
          </form>
        ) : null}

        <div class="toolbar">
          <Segmented<KindFilter> wrap size="sm" label="Filter base models by family" value={filter.get()} onchange={(v) => filter.set(v)} options={KIND_OPTIONS} />
          {selected.get() ? (
            <div class="mode-pill">
              <Badge tone={transferSummaryCopy(selected.get()!).tone}>{transferSummaryCopy(selected.get()!).label}</Badge>
            </div>
          ) : null}
        </div>

        {props.error && !props.models.length ? (
          <ErrorState error={props.error} title="Could not load RL base models" retry={props.onRetry} compact />
        ) : props.loading && !props.models.length ? (
          <div class="card-grid" aria-hidden="true">
            <Skeleton h="120px" r="var(--radius-md)" />
            <Skeleton h="120px" r="var(--radius-md)" />
            <Skeleton h="120px" r="var(--radius-md)" />
          </div>
        ) : visible.get().length === 0 ? (
          <EmptyState
            icon={Box}
            title={props.models.length ? 'No base models in this family' : 'No base models found'}
            description={props.models.length ? 'Try another filter or register a .folo checkpoint from disk.' : 'Train a Vision detector or World model, or register a .folo checkpoint above.'}
          />
        ) : (
          <div class="card-grid" role="radiogroup" aria-label="RL base models" onkeydown={onModelKey}>
            <For each={visible.get()} key={(m) => m.id}>
              {(m, index) => {
                const isSel = () => props.selectedId === m().id;
                const mode = () => transferSummaryCopy(m(), true);
                return (
                  <button
                    type="button"
                    role="radio"
                    aria-checked={isSel()}
                    tabindex={index() === tabTarget.get() ? 0 : -1}
                    class="model-card"
                    class:selected={isSel()}
                    data-base-model={m().id}
                    onclick={() => props.onSelect(m().id)}
                  >
                    <div class="card-top">
                      <span class="model-name">{m().name}</span>
                      <span class="card-badges">
                        <Badge tone={BASE_KIND_TONE[m().kind]}>{BASE_KIND_LABEL[m().kind]}</Badge>
                        {isSel() ? <span class="check" aria-hidden="true"><Check size={14} strokeWidth={2.2} /></span> : null}
                      </span>
                    </div>
                    <div class="card-meta num">
                      <Meta>
                        <Ident value={m().arch} />
                        <span>{`${m().resolution[0]}×${m().resolution[1]}`}</span>
                        <span>{formatActionSpace(m().action_space)}</span>
                        <span>{bytes(m().size_bytes, prefs.units)}</span>
                      </Meta>
                    </div>
                    {m().classes.length > 0 ? (
                      <ul class="chips" aria-label="Classes">
                        <Index each={m().classes.slice(0, 5)}>
                          {(c, i) => (
                            <li class="chip">
                              <span class="sw" style:background={classColor(i)}></span>
                              <span>{c()}</span>
                            </li>
                          )}
                        </Index>
                        {m().classes.length > 5 ? <li class="chip more">{`+${m().classes.length - 5}`}</li> : null}
                      </ul>
                    ) : null}
                    <div class="card-foot">
                      <Badge tone={mode().tone}>{mode().label}</Badge>
                    </div>
                  </button>
                );
              }}
            </For>
          </div>
        )}
      </div>
    </Panel>
  );
}

css`
  .base-wrap { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); }
  .toolbar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-3); }
  .mode-pill { display: flex; align-items: center; min-width: 0; }
  .mode-pill :global(.badge), .card-foot :global(.badge) { height: auto; min-height: 20px; white-space: normal; line-height: var(--type-sm-line); padding-block: 2px; }
  .reg-form { display: grid; gap: var(--space-3); padding: var(--space-4); border-radius: var(--radius-md); background: var(--bg-inset); border: 1px solid var(--line-default); }
  .reg-grid { display: grid; grid-template-columns: 1.5fr 1fr 1.2fr; gap: var(--space-3); }
  .reg-acts { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(260px, 100%), 1fr)); gap: var(--space-3); }
  .model-card { display: flex; flex-direction: column; min-width: 0; gap: var(--space-2); padding: var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-raised); text-align: left; cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard); }
  .model-card:hover { border-color: var(--line-strong); background: var(--bg-hover); }
  .model-card.selected { border-color: var(--accent-line); background: var(--bg-selected); }
  .card-top { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-2); }
  .model-name { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-semibold); color: var(--text-primary); overflow-wrap: anywhere; }
  .card-badges { display: inline-flex; align-items: center; gap: var(--space-1); flex-shrink: 0; }
  .check { display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: var(--radius-full); background: var(--accent-solid); color: var(--accent-on); }
  .card-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .chips { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .chip { display: inline-flex; align-items: center; gap: 4px; min-height: 20px; overflow-wrap: anywhere; padding: 0 var(--space-1-5); border-radius: var(--radius-sm); background: var(--bg-active); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .chip.more { color: var(--text-tertiary); }
  .sw { width: 6px; height: 6px; border-radius: 2px; flex-shrink: 0; }
  .card-foot { margin-top: auto; padding-top: var(--space-1); }
  @media (max-width: 1023px) { .reg-grid { grid-template-columns: minmax(0, 1fr); } }
`;
