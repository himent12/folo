// Shared RL Studio labels, preset defaults, status adapters, and base-model-aware quick prompts.
import type {
  RlBaseModel, RlBaseModelKind, RlEnvDifficulty, RlPreset, RlRun, RlRunIteration, RlRunPhase, RlRunStatus, RunStatus,
  WorldActionSpace,
} from '$lib/api/types';
import type { OwnStatus } from '$lib/ui/StatusBadge';

export type RlTab = 'studio' | 'runs' | 'policies';
export type DifficultySpread = 'curriculum' | 'uniform' | 'hard';
export type EnvSourceFilter = 'all' | 'agent' | 'builtin';

export const BASE_KIND_LABEL: Record<RlBaseModelKind, string> = {
  detect: 'Vision Detector',
  world: 'World Model',
  omni: 'Omni',
  'omni-rl': 'RL Policy',
};

export const BASE_KIND_TONE: Record<RlBaseModelKind, 'info' | 'accent' | 'success' | 'warning'> = {
  detect: 'info',
  world: 'warning',
  omni: 'accent',
  'omni-rl': 'success',
};

export const DIFFICULTY_LABEL: Record<RlEnvDifficulty, string> = {
  easy: 'Easy',
  medium: 'Medium',
  hard: 'Hard',
  adversarial: 'Adversarial',
};

export const DIFFICULTY_TONE: Record<RlEnvDifficulty, 'success' | 'neutral' | 'warning' | 'danger'> = {
  easy: 'success',
  medium: 'neutral',
  hard: 'warning',
  adversarial: 'danger',
};

export const PHASE_ORDER: readonly RlRunPhase[] = [
  'preparing_base',
  'adapting_dynamics',
  'collecting_episodes',
  'training_rl',
  'evaluating',
  'done',
];

export const PHASE_LABEL: Record<RlRunPhase, string> = {
  queued: 'Queued',
  preparing_base: 'Preparing base',
  adapting_dynamics: 'Adapting dynamics',
  collecting_episodes: 'Collecting episodes',
  training_rl: 'Training RL',
  evaluating: 'Evaluating',
  done: 'Done',
  failed: 'Failed',
  stopped: 'Stopped',
};

export const PRESET_DEFAULTS: Record<RlPreset, { iterations: number; episodesPerEnv: number; dynaRounds: number; horizon: number; adaptEpochs: number }> = {
  fast: { iterations: 8, episodesPerEnv: 2, dynaRounds: 1, horizon: 4, adaptEpochs: 1 },
  balanced: { iterations: 20, episodesPerEnv: 4, dynaRounds: 2, horizon: 6, adaptEpochs: 2 },
  sota: { iterations: 40, episodesPerEnv: 6, dynaRounds: 4, horizon: 10, adaptEpochs: 3 },
};

export const isRlTerminal = (status: RlRunStatus | RlRunPhase): status is 'done' | 'failed' | 'stopped' =>
  status === 'done' || status === 'failed' || status === 'stopped';

/** Monotonic status rank for reconciling polled snapshots against live SSE state. */
export const rlStatusRank = (status: RlRunStatus): number =>
  status === 'queued' ? 0 : status === 'running' ? 1 : 2;

/** Monotonic pipeline phase tier (`adapting_dynamics` and `collecting_episodes` share tier 2). */
export function rlPhaseTier(phase: RlRunPhase): number {
  switch (phase) {
    case 'queued': return 0;
    case 'preparing_base': return 1;
    case 'adapting_dynamics':
    case 'collecting_episodes': return 2;
    case 'training_rl': return 3;
    case 'evaluating': return 4;
    case 'done':
    case 'failed':
    case 'stopped': return 5;
  }
}

/** Maps an SSE `StatusEvent.status` (`RunStatus | RlRunStatus`) onto `RlRunStatus`. */
export function mapRlEventStatus(status: RunStatus | RlRunStatus): RlRunStatus {
  if (status === 'completed') return 'done';
  if (status === 'stopping') return 'running';
  return status === 'queued' || isRlTerminal(status) ? status : 'running';
}

/** Reconciles RL iteration histories, deduplicating by `iteration` and sorting ascending. */
export function mergeRlIterations(
  existing: readonly RlRunIteration[],
  incoming: readonly RlRunIteration[],
): RlRunIteration[] {
  if (!incoming.length) return [...existing];
  const byIter = new Map<number, RlRunIteration>();
  for (const it of existing) byIter.set(it.iteration, it);
  for (const it of incoming) byIter.set(it.iteration, it);
  return [...byIter.values()].sort((a, b) => a.iteration - b.iteration);
}

export function rlRunBadgeState(run: Pick<RlRun, 'status' | 'phase'>): OwnStatus {
  if (isRlTerminal(run.status) || run.status === 'queued') {
    return { status: run.status === 'done' ? 'completed' : run.status, label: PHASE_LABEL[run.status] };
  }
  const label =
    run.phase === 'queued' || isRlTerminal(run.phase)
      ? 'Running'
      : PHASE_LABEL[run.phase];
  return { status: 'running', label };
}

export function formatActionSpace(space: WorldActionSpace | null | undefined): string {
  if (!space || space.kind === 'unknown') return 'Auto action space';
  if (space.kind === 'discrete') return `Discrete (${space.names.length})`;
  return `Continuous (${space.dim}D)`;
}

/** Keep the repeated card label short. The selection summary explains the full transfer path. */
export function transferSummaryCopy(model: RlBaseModel, compact = false): { label: string; tone: 'success' | 'info' } {
  if (model.ready_for_direct_rl) {
    return {
      label: model.kind === 'omni-rl' ? 'Continue RL directly' : 'Direct Omni RL',
      tone: 'success',
    };
  }
  return { label: compact ? 'Transfer weights and adapt dynamics' : 'Auto weight-transfer + dynamics adaptation → RL', tone: 'info' };
}

/** Tailored starter goals adapted to the selected base model's kind and semantic classes. */
export function quickPromptsFor(model: RlBaseModel | null): string[] {
  if (!model) {
    return [
      'Build a progressive curriculum from basic target tracking to fast hazard avoidance.',
      'Stress-test closed-loop control under occlusion, motion blur, and decoy targets.',
    ];
  }
  const c0 = model.classes[0], c1 = model.classes[1];
  if (model.kind === 'detect') {
    const pair = c0 && c1 ? `${c0} and ${c1}` : c0 ?? 'detected objects';
    return [
      `Track and center on ${pair} under rapid motion, partial occlusion, and clutter.`,
      `Prioritize high-value ${c0 ?? 'targets'} while avoiding distractors and edge-of-frame dropouts.`,
      `Build an easy-to-adversarial inspection curriculum tailored to ${model.name}'s classes.`,
    ];
  }
  if (model.kind === 'world') {
    return [
      `Exploit ${model.name}'s dynamics to plan 6-step maneuvers around moving obstacles.`,
      `Design hard and adversarial perturbation scenarios to close sim-to-real rollout drift.`,
      `Create a 4-stage curriculum progressing from open-space navigation to tight corridors.`,
    ];
  }
  const focus = c0 && c1 ? `${c0} reaching ${c1}` : 'multi-object goals';
  return [
    `Train ${focus} with increasing hazard density and crosswind perturbations.`,
    `Generate adversarial edge cases with decoys, narrow gaps, and sparse terminal rewards.`,
    `Build a balanced easy-to-hard curriculum to boost cross-environment return.`,
  ];
}
