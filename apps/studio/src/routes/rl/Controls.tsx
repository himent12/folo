// Shared RL Studio labels, status helpers, presets, quick prompts, and reusable controls.
import Download from '$icons/download';
import Sparkles from '$icons/sparkles';
import { computed, css, Index, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { Resource } from '$lib/api/resource';
import type {
  RlBaseModel, RlBaseModelKind, RlEnvDifficulty, RlPreset, RlRun, RlRunIteration, RlRunPhase, RlRunStatus, RunStatus,
  WorldActionSpace,
} from '$lib/api/types';
import { classColor } from '$lib/design/tokens';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import Gate from '$lib/ui/Gate';
import Skeleton from '$lib/ui/Skeleton';
import type { OwnStatus } from '$lib/ui/StatusBadge';
import type { IconType } from '$lib/ui/types';

export type RlTab = 'studio' | 'runs' | 'policies';
export type DifficultySpread = 'curriculum' | 'uniform' | 'hard';
export type EnvSourceFilter = 'all' | 'agent' | 'builtin';

export const BASE_KIND_LABEL: Record<RlBaseModelKind, string> = { detect: 'Vision Detector', world: 'World Model', omni: 'Omni', 'omni-rl': 'RL Policy' };
export const BASE_KIND_TONE: Record<RlBaseModelKind, 'info' | 'accent' | 'success' | 'warning'> = { detect: 'info', world: 'warning', omni: 'accent', 'omni-rl': 'success' };
export const DIFFICULTY_LABEL: Record<RlEnvDifficulty, string> = { easy: 'Easy', medium: 'Medium', hard: 'Hard', adversarial: 'Adversarial' };
export const DIFFICULTY_TONE: Record<RlEnvDifficulty, 'success' | 'neutral' | 'warning' | 'danger'> = { easy: 'success', medium: 'neutral', hard: 'warning', adversarial: 'danger' };
export const PHASE_ORDER: readonly RlRunPhase[] = ['preparing_base', 'adapting_dynamics', 'collecting_episodes', 'training_rl', 'evaluating', 'done'];
export const PHASE_LABEL: Record<RlRunPhase, string> = {
  queued: 'Queued', preparing_base: 'Preparing base', adapting_dynamics: 'Adapting dynamics', collecting_episodes: 'Collecting episodes',
  training_rl: 'Training RL', evaluating: 'Evaluating', done: 'Done', failed: 'Failed', stopped: 'Stopped',
};
export const PRESET_DEFAULTS: Record<RlPreset, { iterations: number; episodesPerEnv: number; dynaRounds: number; horizon: number; adaptEpochs: number }> = {
  fast: { iterations: 8, episodesPerEnv: 2, dynaRounds: 1, horizon: 4, adaptEpochs: 1 },
  balanced: { iterations: 20, episodesPerEnv: 4, dynaRounds: 2, horizon: 6, adaptEpochs: 2 },
  sota: { iterations: 40, episodesPerEnv: 6, dynaRounds: 4, horizon: 10, adaptEpochs: 3 },
};
const PHASE_TIER: Record<RlRunPhase, number> = {
  queued: 0, preparing_base: 1, adapting_dynamics: 2, collecting_episodes: 2, training_rl: 3, evaluating: 4, done: 5, failed: 5, stopped: 5,
};

export const isRlTerminal = (status: RlRunStatus | RlRunPhase): status is 'done' | 'failed' | 'stopped' =>
  status === 'done' || status === 'failed' || status === 'stopped';
export const rlStatusRank = (status: RlRunStatus): number => (status === 'queued' ? 0 : status === 'running' ? 1 : 2);
export const rlPhaseTier = (phase: RlRunPhase): number => PHASE_TIER[phase];
export const mapRlEventStatus = (status: RunStatus | RlRunStatus): RlRunStatus =>
  status === 'completed' ? 'done' : status === 'stopping' ? 'running' : status === 'queued' || isRlTerminal(status) ? status : 'running';

export function mergeRlIterations(existing: readonly RlRunIteration[], incoming: readonly RlRunIteration[]): RlRunIteration[] {
  if (!incoming.length) return [...existing];
  const byIter = new Map<number, RlRunIteration>();
  for (const it of existing) byIter.set(it.iteration, it);
  for (const it of incoming) byIter.set(it.iteration, it);
  return [...byIter.values()].sort((a, b) => a.iteration - b.iteration);
}

export const rlRunBadgeState = (run: Pick<RlRun, 'status' | 'phase'>): OwnStatus =>
  isRlTerminal(run.status) || run.status === 'queued'
    ? { status: run.status === 'done' ? 'completed' : run.status, label: PHASE_LABEL[run.status] }
    : { status: 'running', label: run.phase === 'queued' || isRlTerminal(run.phase) ? 'Running' : PHASE_LABEL[run.phase] };

export const formatActionSpace = (space: WorldActionSpace | null | undefined): string =>
  !space || space.kind === 'unknown' ? 'Auto action space' : space.kind === 'discrete' ? `Discrete (${space.names.length})` : `Continuous (${space.dim}D)`;

export const transferSummaryCopy = (model: RlBaseModel, compact = false): { label: string; tone: 'success' | 'info' } =>
  model.ready_for_direct_rl
    ? { label: model.kind === 'omni-rl' ? 'Continue RL directly' : 'Direct Omni RL', tone: 'success' }
    : { label: compact ? 'Transfer weights and adapt dynamics' : 'Auto weight-transfer + dynamics adaptation → RL', tone: 'info' };

export function quickPromptsFor(model: RlBaseModel | null): string[] {
  if (!model) return [
    'Build a progressive curriculum from basic target tracking to fast hazard avoidance.',
    'Stress-test closed-loop control under occlusion, motion blur, and decoy targets.',
  ];
  const [c0, c1] = model.classes;
  if (model.kind === 'detect') return [
    `Track and center on ${c0 && c1 ? `${c0} and ${c1}` : c0 ?? 'detected objects'} under rapid motion, partial occlusion, and clutter.`,
    `Prioritize high-value ${c0 ?? 'targets'} while avoiding distractors and edge-of-frame dropouts.`,
    `Build an easy-to-adversarial inspection curriculum tailored to ${model.name}'s classes.`,
  ];
  if (model.kind === 'world') return [
    `Exploit ${model.name}'s dynamics to plan 6-step maneuvers around moving obstacles.`,
    'Design hard and adversarial perturbation scenarios to close sim-to-real rollout drift.',
    'Create a 4-stage curriculum progressing from open-space navigation to tight corridors.',
  ];
  return [
    `Train ${c0 && c1 ? `${c0} reaching ${c1}` : 'multi-object goals'} with increasing hazard density and crosswind perturbations.`,
    'Generate adversarial edge cases with decoys, narrow gaps, and sparse terminal rewards.',
    'Build a balanced easy-to-hard curriculum to boost cross-environment return.',
  ];
}

export const ContinuePolicy = (props: { id: string; onContinue?: (id: string) => void }) => (
  <Button size="sm" variant="primary" icon={Sparkles} href={href(`/rl?base=${encodeURIComponent(`omni-rl:${props.id}`)}`)}
    onclick={props.onContinue ? (e) => { e.preventDefault(); props.onContinue!(props.id); } : undefined}>Continue RL</Button>
);

export function DownloadPolicy(props: { id: string; name?: string }) {
  const download = {
    size: 'sm' as const, icon: Download,
    get disabled() { return hub.mode === 'mock'; },
    get href() { return hub.mode === 'mock' ? undefined : hub.api.rlPolicyWeightsUrl(props.id); },
  };
  return props.name !== undefined
    ? <Button {...download} variant="ghost" aria-label={`Download ${props.name} weights`} title={hub.mode === 'mock' ? 'Binary weights download requires a live server.' : 'Download .folo'} />
    : <Button {...download} variant="secondary" title={hub.mode === 'mock' ? 'Binary policy download requires a live server.' : 'Download trained policy.folo'}>Download policy.folo</Button>;
}

/** Keep one submission in flight per form. A retired generation can still populate the gallery. */
export function formRequest() {
  const busy = signal(false), error = signal<unknown>(null);
  async function submit<T>(request: () => Promise<T>, success: (result: T) => void, current = () => true) {
    if (busy.peek()) return;
    busy.set(true); error.set(null);
    try { success(await request()); } catch (err) { if (current()) error.set(err); }
    finally { if (current()) busy.set(false); }
  }
  return { busy, error, submit };
}

export const SubmitAction = (props: { icon: IconType; reason: string | null; busy: boolean; submit: () => void; label: string }) => (
  <div class="submit">
    <Gate reason={props.reason}>
      {(why) => <Button variant="primary" icon={props.icon} loading={props.busy} disabled={!!why()} aria-describedby={why()} onclick={props.submit}>{props.label}</Button>}
    </Gate>
    {props.reason ? <span class="gate-why">{props.reason}</span> : null}
  </div>
);

/** Filter the current card list without discarding a selection outside the active filter. */
export function cardList<T, Filter extends string>(source: Resource<T[]>, group: (item: T) => string) {
  const filter = signal<Filter | 'all'>('all');
  const items = computed(() => source.data ?? []);
  const visible = computed(() => {
    const selected = filter.get();
    return selected === 'all' ? items.get() : items.get().filter((item) => group(item) === selected);
  });
  return { filter, items, visible, retry: () => source.refresh() };
}

export const CardSkeletons = (props: { height: string }) => <>{Array.from({ length: 3 }, () => <Skeleton h={props.height} r="var(--radius-md)" />)}</>;

export const CardClasses = (props: { classes: string[]; label: string; showMore?: boolean }) => (
  <>
    {props.classes.length ? (
      <ul class="chips" aria-label={props.label}>
        <Index each={props.classes.slice(0, 5)}>
          {(name, i) => <li class="chip"><span class="sw" style:background={classColor(i)}></span><span>{name()}</span></li>}
        </Index>
        {props.showMore && props.classes.length > 5 ? <li class="chip more">{`+${props.classes.length - 5}`}</li> : null}
      </ul>
    ) : null}
  </>
);

css`
  .submit { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
  .gate-why { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .chips { display: flex; flex-wrap: wrap; gap: var(--space-1); }
  .chip { display: inline-flex; align-items: center; gap: 4px; min-height: 20px; overflow-wrap: anywhere; padding: 0 var(--space-1-5); border-radius: var(--radius-sm); background: var(--bg-active); font-size: var(--type-sm-size); color: var(--text-secondary); }
  .chip.more { color: var(--text-tertiary); }
  .sw { width: 6px; height: 6px; border-radius: 2px; flex-shrink: 0; }
`;
