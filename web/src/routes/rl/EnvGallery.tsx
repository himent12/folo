// Step 2B of RL Studio: preview, re-seed, filter, and select RL environments for multi-env training.
import Check from '$icons/check';
import FlaskConical from '$icons/flask-conical';
import RefreshCw from '$icons/refresh-cw';
import Trash2 from '$icons/trash-2';
import { computed, css, For, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Resource } from '$lib/api/resource';
import type { RlEnv } from '$lib/api/types';
import { count, num } from '$lib/format';
import { AGENT_NAME } from '$lib/label';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import { toast } from '$lib/ui/toast';
import { CardClasses, CardSkeletons, cardList } from './Controls';
import { DIFFICULTY_LABEL, DIFFICULTY_TONE, formatActionSpace, type EnvSourceFilter } from './state';

const FILTER_OPTIONS: { value: EnvSourceFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'agent', label: 'Agent-generated' },
  { value: 'builtin', label: 'Built-in' },
];

function sourceLabel(env: RlEnv): string {
  if (env.source === 'agent') {
    const who = env.generated_by ? AGENT_NAME[env.generated_by.agent] : 'Agent';
    return `Agent: ${who}`;
  }
  return env.source === 'builtin' ? 'Built-in' : 'Custom';
}

export default function EnvGallery(props: {
  source: Resource<RlEnv[]>;
  selectedIds: readonly string[];
  loadedSelectionCount: number;
  onToggle: (id: string) => void;
  onSelectIds: (ids: string[]) => void;
  onDeleted: (id: string) => void;
}) {
  const { filter, items: envs, visible, retry } = cardList<RlEnv, EnvSourceFilter>(props.source, (e) => e.source);
  const loading = computed(() => props.source.loading || props.source.refreshing);
  const error = computed(() => props.source.error ?? props.source.stale);
  const seeds = signal<Record<string, number>>({});
  const deleting = signal<string | null>(null);

  const selectedSet = computed(() => new Set(props.selectedIds));
  const incomplete = computed(() => props.loadedSelectionCount !== props.selectedIds.length);
  const refreshNotice = computed(() => {
    if (error.get()) return envs.get().length ? 'Could not refresh RL environments.' : null;
    return incomplete.get() && !loading.get() ? 'Some selected environments are missing.' : null;
  });
  const agentEnvs = computed(() => envs.get().filter((e) => e.source === 'agent'));

  function reseed(id: string, e: Event) {
    e.stopPropagation();
    seeds.set((prev) => ({ ...prev, [id]: ((prev[id] ?? 0) + 1) % 99 }));
  }

  async function removeEnv(env: RlEnv, e: Event) {
    e.stopPropagation();
    if (deleting.peek() === env.id) return;
    deleting.set(env.id);
    try {
      await hub.api.deleteRlEnv(env.id);
      props.onDeleted(env.id);
      toast.info(`Deleted environment ${env.name}.`);
    } catch (err) {
      toast.error(err, 'Could not delete environment');
    } finally {
      if (deleting.peek() === env.id) deleting.set(null);
    }
  }

  return (
    <Panel
      title="RL environments"
      meta={incomplete.get() ? `${num(props.selectedIds.length)} selected` : `${num(props.selectedIds.length)} selected of ${num(envs.get().length)}`}
      actions={() => (
        <div class="gal-acts">
          {agentEnvs.get().length > 0 ? (
            <Button size="sm" variant="secondary" disabled={loading.get() || !!refreshNotice.get()} onclick={() => props.onSelectIds(agentEnvs.get().map((e) => e.id))}>
              {`Select all generated (${agentEnvs.get().length})`}
            </Button>
          ) : null}
          {props.selectedIds.length > 0 ? (
            <Button size="sm" variant="ghost" onclick={() => props.onSelectIds([])}>Clear</Button>
          ) : null}
        </div>
      )}
    >
      <div class="gal-wrap">
        <div class="gal-bar">
          <Segmented<EnvSourceFilter> wrap size="sm" label="Filter environments by source" bind:value={filter} options={FILTER_OPTIONS} />
          <span class="sel-note num">
            {incomplete.get() ? `${num(props.loadedSelectionCount)} of ${count(props.selectedIds.length, 'selected environment')} loaded`
              : props.selectedIds.length === 0 ? 'Select one or more environments to launch RL training.'
              : `${count(props.selectedIds.length, 'environment')} queued for training`}
          </span>
        </div>

        {refreshNotice.get() ? (
          <div class="gal-bar" role="status">
            <span class="sel-note">{refreshNotice.get()}</span>
            <Button size="sm" icon={RefreshCw} loading={loading.get()} onclick={retry}>Retry</Button>
          </div>
        ) : null}

        {error.get() && !envs.get().length ? (
          <ErrorState error={error.get()} title="Could not load RL environments" retry={retry} compact />
        ) : loading.get() && !envs.get().length ? (
          <div class="env-grid" aria-hidden="true">
            <CardSkeletons height="240px" />
          </div>
        ) : visible.get().length === 0 ? (
          <EmptyState
            icon={FlaskConical}
            title={envs.get().length ? 'No environments match this filter' : 'No RL environments yet'}
            description="Generate a tailored batch with Codex, Antigravity, or Claude Code above."
          />
        ) : (
          <div class="env-grid" data-rl-env-gallery>
            <For each={visible.get()} key={(e) => e.id}>
              {(env) => {
                const isSel = () => selectedSet.get().has(env().id);
                const seed = () => seeds.get()[env().id] ?? 0;
                const preview = () => hub.api.rlEnvPreviewUrl(env().id, seed(), 0);
                return (
                  <article class="env-card" class:selected={isSel()} data-rl-env-id={env().id}>
                    <div class="preview-box">
                      <img src={preview()} alt={`Preview of ${env().name} (seed ${seed()})`} loading="lazy" />
                      <button
                        type="button"
                        class="pick-box"
                        role="checkbox"
                        aria-checked={isSel()}
                        aria-label={`Select ${env().name}`}
                        onclick={() => props.onToggle(env().id)}
                      >
                        {isSel() ? <Check size={14} strokeWidth={2.4} /> : null}
                      </button>
                      <Button
                        size="sm"
                        variant="secondary"
                        icon={RefreshCw}
                        aria-label={`Re-seed preview for ${env().name}`}
                        title="Re-seed preview"
                        onclick={(e) => reseed(env().id, e)}
                      >
                        Re-seed
                      </Button>
                    </div>

                    <div class="env-body" onclick={() => props.onToggle(env().id)}>
                      <div class="env-head">
                        <h3 class="env-name">{env().name}</h3>
                        {env().source !== 'builtin' ? (
                          <Button
                            size="sm"
                            variant="ghost"
                            icon={Trash2}
                            aria-label={`Delete ${env().name}`}
                            loading={deleting.get() === env().id}
                            onclick={(e) => void removeEnv(env(), e)}
                          />
                        ) : null}
                      </div>

                      <div class="badges">
                        <Badge tone={env().source === 'agent' ? 'accent' : 'neutral'}>{sourceLabel(env())}</Badge>
                        <Badge tone={DIFFICULTY_TONE[env().difficulty]}>{DIFFICULTY_LABEL[env().difficulty]}</Badge>
                      </div>

                      <p class="env-desc">{env().rationale ?? env().description}</p>

                      <CardClasses classes={env().classes} label="Environment classes" />

                      <p class="env-meta num">
                        <Meta>
                          <span>{`${env().resolution[0]}×${env().resolution[1]}`}</span>
                          <span>{`${env().max_steps} steps`}</span>
                          <span>{formatActionSpace(env().action_space)}</span>
                        </Meta>
                      </p>
                    </div>
                  </article>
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
  .gal-wrap { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--space-4); }
  .gal-acts, .gal-bar { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .gal-bar { justify-content: space-between; }
  .sel-note { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .env-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(264px, 100%), 1fr)); gap: var(--space-3); }
  .env-card { display: grid; grid-template-rows: auto 1fr; border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-raised); overflow: hidden; transition: border-color var(--dur-fast) var(--ease-standard), box-shadow var(--dur-fast) var(--ease-standard); }
  .env-card:hover { border-color: var(--line-strong); }
  .env-card.selected { border-color: var(--accent-line); box-shadow: inset 0 0 0 1px var(--accent-line); }
  .preview-box { position: relative; aspect-ratio: 16 / 10; background: var(--bg-inset); overflow: hidden; border-bottom: 1px solid var(--line-subtle); }
  .preview-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .pick-box { position: absolute; top: var(--space-2); left: var(--space-2); width: 24px; height: 24px; display: inline-grid; place-items: center; border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: var(--bg-panel); color: var(--accent-on); cursor: pointer; }
  .env-card.selected .pick-box { background: var(--accent-solid); border-color: var(--accent-solid); }
  .preview-box :global(.btn) { position: absolute; right: var(--space-2); bottom: var(--space-2); }
  .env-body { display: grid; align-content: start; gap: var(--space-2); padding: var(--space-3); cursor: pointer; }
  .env-head { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-2); }
  .env-name { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-semibold); color: var(--text-primary); overflow-wrap: anywhere; }
  .badges { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .env-desc { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
  .env-meta { font-size: var(--type-sm-size); color: var(--text-tertiary); margin-top: auto; }
`;
