// Deterministic in-browser mock for `/api/rl/*`: base models, agent-generated RL environments, live RL runs + SSE, and policies.
import { ApiError, type RlEventHandlers } from '../client';
import type {
  CreateRlEnvRequest, GenerateRlEnvsRequest, GenerateRlEnvsResponse, LabelAgent, Model, RegisterRlBaseModel,
  RlBaseModel, RlBaseModelKind, RlEnv, RlEnvDifficulty, RlEnvScore, RlEnvsQuery, RlPolicy, RlPreset, RlRun,
  RlRunConfig, RlRunIteration, RlRunPhase, RlRunMetrics, RlTransferSummary, WorldActionSpace, WorldModel,
} from '../types';
import { AGENT_NAME } from '../../label';
import { resolveAvailableAgent } from './label';
import { hash, rng } from './rng';
import { agentCallUsage, badBody, byCreatedDesc, checkInt, clamp, conflict, DAY, EventHub, HOUR, iso, MIN, mustFind, r2, r3, shortId } from './util';

const DEFAULT_ACTIONS: WorldActionSpace = { kind: 'discrete', names: ['noop', 'up', 'down', 'left', 'right'] };
const DIFFICULTIES: readonly RlEnvDifficulty[] = ['easy', 'medium', 'hard', 'adversarial'];
const PALETTE = ['#4cc9f0', '#c5f82a', '#ffb703', '#ff5c5c', '#a78bfa', '#34d399'] as const;

const PRESET_ITER_DEFAULTS: Record<RlPreset, number> = { fast: 8, balanced: 20, sota: 40 };

const DIFF_SPREAD: Record<string, readonly RlEnvDifficulty[]> = {
  curriculum: ['easy', 'medium', 'hard', 'adversarial'],
  'easy-to-hard': ['easy', 'medium', 'hard', 'adversarial'],
  uniform: ['medium', 'medium', 'medium', 'medium'],
  hard: ['hard', 'hard', 'adversarial', 'adversarial'],
  adversarial: ['hard', 'adversarial', 'adversarial', 'adversarial'],
};

const ARCHETYPES = [
  { tag: 'Target Acquisition', verb: 'Acquire and center on', focus: 'precision approach and steady tracking' },
  { tag: 'Dynamic Evasion', verb: 'Evade moving hazards around', focus: 'obstacle clearance under motion blur' },
  { tag: 'Occluded Corridor', verb: 'Re-acquire occluded', focus: 'memory-guided tracking across occlusion' },
  { tag: 'Multi-Object Triage', verb: 'Prioritize high-value', focus: 'multi-target sequencing with sparse reward' },
  { tag: 'Edge Stress Test', verb: 'Stabilize control on', focus: 'adversarial lighting, drift, and jitter' },
  { tag: 'Sprint Intercept', verb: 'Intercept fast-moving', focus: 'predictive lead and short-horizon planning' },
] as const;

const escXml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Renders a deterministic SVG data-URL preview for an RL environment at `(seed, step)`. */
export function renderEnvPreviewDataUrl(env: Pick<RlEnv, 'id' | 'name' | 'difficulty' | 'classes' | 'resolution'>, seed = 0, step = 0): string {
  const r = rng(hash(`${env.id}:${seed}:${step}`));
  const w = 240, h = 150;
  const classes = env.classes.length ? env.classes.slice(0, 4) : ['actor', 'target', 'hazard'];
  const bg = env.difficulty === 'adversarial' ? '#18111a' : env.difficulty === 'hard' ? '#131722' : '#0f161c';
  const grid: string[] = [];
  for (let x = 24; x < w; x += 24) grid.push(`<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="#ffffff12" stroke-width="1"/>`);
  for (let y = 25; y < h; y += 25) grid.push(`<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="#ffffff12" stroke-width="1"/>`);

  const actorX = Math.round(34 + r() * 44), actorY = Math.round(40 + r() * 72);
  const goalX = Math.round(164 + r() * 46), goalY = Math.round(34 + r() * 76);
  const midX = Math.round((actorX + goalX) / 2 + (r() - 0.5) * 28), midY = Math.round((actorY + goalY) / 2 + (r() - 0.5) * 34);
  const entities: string[] = [
    `<path d="M${actorX},${actorY} Q${midX},${midY} ${goalX},${goalY}" fill="none" stroke="#c5f82a88" stroke-width="1.75" stroke-dasharray="4 3"/>`,
    `<circle cx="${actorX}" cy="${actorY}" r="9" fill="#4cc9f033" stroke="#4cc9f0" stroke-width="2"/>`,
    `<text x="${actorX}" y="${actorY - 12}" fill="#e8edf6" font-size="9" font-family="monospace" text-anchor="middle">${escXml(classes[0] ?? 'actor')}</text>`,
    `<rect x="${goalX - 8}" y="${goalY - 8}" width="16" height="16" rx="3" fill="#c5f82a33" stroke="#c5f82a" stroke-width="2"/>`,
    `<text x="${goalX}" y="${goalY - 12}" fill="#c5f82a" font-size="9" font-family="monospace" text-anchor="middle">${escXml(classes[1] ?? 'target')}</text>`,
  ];
  const extras = env.difficulty === 'easy' ? 2 : env.difficulty === 'medium' ? 3 : 5;
  for (let i = 0; i < extras; i++) {
    const hx = Math.round(58 + r() * 118), hy = Math.round(28 + r() * 94), col = PALETTE[(i + 2) % PALETTE.length]!;
    const label = classes[(i + 2) % classes.length] ?? 'hazard';
    entities.push(`<polygon points="${hx},${hy - 8} ${hx + 8},${hy + 6} ${hx - 8},${hy + 6}" fill="${col}33" stroke="${col}" stroke-width="1.6"/>`);
    if (i < 2) entities.push(`<text x="${hx}" y="${hy + 17}" fill="${col}" font-size="8" font-family="monospace" text-anchor="middle">${escXml(label)}</text>`);
  }
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">` +
    `<rect width="${w}" height="${h}" fill="${bg}"/>${grid.join('')}${entities.join('')}` +
    `<rect x="6" y="6" width="84" height="16" rx="4" fill="#090b0fcc"/>` +
    `<text x="12" y="17" fill="#b6bdc8" font-size="9" font-family="monospace">seed ${seed} · t=${step}</text>` +
    `<rect x="${w - 66}" y="6" width="60" height="16" rx="4" fill="#090b0fcc"/>` +
    `<text x="${w - 36}" y="17" fill="#939caa" font-size="9" font-family="monospace" text-anchor="middle">${env.resolution[0]}x${env.resolution[1]}</text>` +
    `</svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

interface MockRlRunState {
  id: string;
  name: string;
  config: Required<Pick<RlRunConfig, 'base_model_id' | 'env_ids' | 'preset' | 'iterations' | 'episodes_per_env' | 'dyna_rounds' | 'horizon' | 'batch_size' | 'adapt_epochs' | 'device' | 'amp' | 'ranked' | 'seed'>> & Pick<RlRunConfig, 'name' | 'objectives'>;
  base: RlBaseModel;
  envNames: string[];
  createdAt: number;
  startedAt: number;
  stepMs: number;
  transfer: RlTransferSummary;
  needsAdapt: boolean;
  stoppedAt?: number;
  failedError?: string;
  policyId?: string;
  lastEmittedPhase: RlRunPhase | null;
  lastEmittedIter: number;
  emittedEval: boolean;
  emittedTerminal: boolean;
}

export interface MockRlSources {
  detectModels: () => Model[];
  worldModels: () => WorldModel[];
  agents: () => LabelAgent[];
}

export class MockRl {
  #t0: number;
  #nextId = 1;
  #registered: RlBaseModel[] = [];
  #envs: RlEnv[] = [];
  #runs: MockRlRunState[] = [];
  #policies: RlPolicy[] = [];
  #hub = new EventHub<RlEventHandlers>();
  #fastTicks: boolean;

  constructor(t0: number, readonly src: MockRlSources, empty = false, fastTicks = false) {
    this.#t0 = t0;
    this.#fastTicks = fastTicks;
    if (!empty) this.#seed();
  }

  #seed() {
    const t0 = this.#t0;
    const mkEnv = (e: Omit<RlEnv, 'preview_url'>): RlEnv => ({
      ...e, preview_url: `/api/rl/envs/${encodeURIComponent(e.id)}/preview`,
    });
    this.#envs = [
      mkEnv({
        id: 'builtin_arena_chase', name: 'Arena Chase', description: 'Navigate a 2D arena to capture moving targets while dodging patrolling hazards.',
        source: 'builtin', difficulty: 'medium', resolution: [64, 64], fps: 15, max_steps: 120,
        action_space: DEFAULT_ACTIONS, classes: ['player', 'goal', 'hazard'],
        objectives: [{ kind: 'approach', actor_class: 'player', target_class: 'goal', weight: 1.0 }, { kind: 'avoid', actor_class: 'player', hazard_class: 'hazard', min_dist_norm: 0.14, penalty: 1.5 }],
        rationale: 'Core spatial navigation and dynamic hazard avoidance benchmark.', created: iso(t0 - 12 * DAY),
      }),
      mkEnv({
        id: 'builtin_conveyor_sort', name: 'Conveyor Triage', description: 'Track moving parts on a belt and align the actuator with target classes.',
        source: 'builtin', difficulty: 'easy', resolution: [64, 64], fps: 15, max_steps: 100,
        action_space: { kind: 'discrete', names: ['noop', 'left', 'right', 'grab'] }, classes: ['bolt', 'nut', 'washer'],
        objectives: [{ kind: 'align_axis', actor_class: 'bolt', target_class: 'nut', axis: 'x', weight: 1.0 }],
        rationale: 'Starter vision-to-control transfer task for industrial detectors.', created: iso(t0 - 10 * DAY),
      }),
      mkEnv({
        id: 'builtin_highway_merge', name: 'Highway Merge', description: 'Continuous steering and throttle control in dense multi-lane traffic.',
        source: 'builtin', difficulty: 'hard', resolution: [96, 64], fps: 20, max_steps: 160,
        action_space: { kind: 'continuous', dim: 2, names: ['steer', 'throttle'], low: [-1, -1], high: [1, 1] },
        classes: ['ego', 'car', 'cone'],
        objectives: [{ kind: 'neural_reward', weight: 1.0 }, { kind: 'avoid', actor_class: 'ego', hazard_class: 'car', min_dist_norm: 0.18, penalty: 2.0 }],
        rationale: 'Continuous control stress test for driving world models.', created: iso(t0 - 8 * DAY),
      }),
      mkEnv({
        id: 'rlenv_seed_occl', name: 'Occluded Fastener Pick', description: 'Agent-synthesized belt task where bolts pass briefly under an overhead gantry.',
        source: 'agent', difficulty: 'hard', base_model_id: 'detect:m_fast_n', base_model_kind: 'detect',
        goal: 'Train a fastener detector to track and pick bolts under brief occlusion.',
        rationale: 'Forces short-term memory when target boxes vanish behind the gantry.',
        generated_by: { agent: 'codex', model: 'gpt-6-astra', effort: 'high' },
        resolution: [64, 64], fps: 15, max_steps: 120, action_space: DEFAULT_ACTIONS,
        classes: ['bolt', 'nut', 'washer'], objectives: [{ kind: 'keep_visible', class_name: 'bolt', bonus: 0.4 }],
        spec: { kind: 'procedural_2d', occlusion_bars: 2 }, created: iso(t0 - 3 * HOUR),
      }),
      mkEnv({
        id: 'rlenv_seed_drift', name: 'Adversarial Arena Drift', description: 'Agent-synthesized arena with wind impulses and decoy targets.',
        source: 'agent', difficulty: 'adversarial', base_model_id: 'omni:omni_arena_n', base_model_kind: 'omni',
        goal: 'Harden arena policy against lateral perturbations and decoy goals.',
        rationale: 'Exposes brittle open-loop rollouts by injecting random crosswind bursts.',
        generated_by: { agent: 'antigravity', model: 'gemini-4-neon', effort: 'high' },
        resolution: [64, 64], fps: 15, max_steps: 140, action_space: DEFAULT_ACTIONS,
        classes: ['player', 'goal', 'hazard'], objectives: [{ kind: 'approach', actor_class: 'player', target_class: 'goal', weight: 1.2 }],
        spec: { kind: 'procedural_2d', wind_std: 0.25, decoys: 2 }, created: iso(t0 - 2 * HOUR),
      }),
    ];

    this.#policies = [
      {
        id: 'rlpol_arena_v1', name: 'arena-omni-rl-v1', run_id: 'rlrun_seed_1',
        base_model_id: 'omni:omni_arena_n', base_model_kind: 'omni', base_model_name: 'folo-omni-arena-n',
        env_ids: ['builtin_arena_chase', 'rlenv_seed_drift'], action_space: DEFAULT_ACTIONS,
        mean_return: 18.4, size_bytes: 11_420_000, created: iso(t0 - 90 * MIN),
      },
    ];

    const seedBase = this.#omniModels()[0]!;
    this.#runs = [
      {
        id: 'rlrun_seed_1', name: 'arena-omni-rl-v1',
        config: {
          name: 'arena-omni-rl-v1', base_model_id: seedBase.id, env_ids: ['builtin_arena_chase', 'rlenv_seed_drift'],
          preset: 'balanced', iterations: 12, episodes_per_env: 4, dyna_rounds: 2, horizon: 6,
          batch_size: 8, adapt_epochs: 0, device: 'gpu:0', amp: false, ranked: true, seed: 42,
        },
        base: seedBase, envNames: ['Arena Chase', 'Adversarial Arena Drift'],
        createdAt: t0 - 2 * HOUR, startedAt: t0 - 2 * HOUR, stepMs: 400,
        transfer: { source_task: 'omni', loaded_tensors: 52, total_tensors: 56, note: 'Loaded full Omni backbone & world head; initialized actor-critic heads.' },
        needsAdapt: false, policyId: 'rlpol_arena_v1',
        lastEmittedPhase: 'done', lastEmittedIter: 12, emittedEval: true, emittedTerminal: true,
      },
    ];
  }

  #omniModels(): RlBaseModel[] {
    return [
      {
        id: 'omni:omni_arena_n', source_id: 'omni_arena_n', kind: 'omni', name: 'folo-omni-arena-n', arch: 'folo-omni-n',
        classes: ['player', 'goal', 'hazard'], resolution: [64, 64], action_space: DEFAULT_ACTIONS,
        predict_reward_done: true, size_bytes: 10_840_000, created: iso(this.#t0 - 4 * DAY), ready_for_direct_rl: true,
      },
    ];
  }

  baseModels(): RlBaseModel[] {
    const detect: RlBaseModel[] = this.src.detectModels().map((m) => ({
      id: `detect:${m.id}`, source_id: m.id, kind: 'detect', name: m.name, arch: m.arch,
      classes: [...m.classes], resolution: [m.imgsz, m.imgsz], action_space: null,
      predict_reward_done: false, size_bytes: m.bytes, created: m.created, path: m.path ?? null, ready_for_direct_rl: false,
    }));
    const world: RlBaseModel[] = this.src.worldModels().filter((m) => m.imgsz > 0).map((m) => ({
      id: `world:${m.id}`, source_id: m.id, kind: 'world', name: m.name, arch: m.arch,
      classes: [], resolution: [m.width ?? m.imgsz, m.height ?? m.imgsz], action_space: structuredClone(m.action_space),
      predict_reward_done: m.predict_reward && m.predict_done, size_bytes: m.bytes, created: m.created, path: m.path ?? null, ready_for_direct_rl: false,
    }));
    const policies: RlBaseModel[] = this.#policies.map((p) => ({
      id: `omni-rl:${p.id}`, source_id: p.id, kind: 'omni-rl', name: p.name, arch: 'folo-omni-rl-n',
      classes: ['player', 'goal', 'hazard'], resolution: [64, 64], action_space: structuredClone(p.action_space),
      predict_reward_done: true, size_bytes: p.size_bytes, created: p.created, ready_for_direct_rl: true,
    }));
    return [...policies, ...this.#omniModels(), ...this.#registered, ...world, ...detect].sort(byCreatedDesc);
  }

  #findBase(id: string): RlBaseModel {
    return mustFind(this.baseModels(), (m) => m.id === id, 'base_model_not_found', `No RL base model '${id}'.`, 'List available base models via GET /api/rl/base-models.');
  }

  registerBaseModel(req: RegisterRlBaseModel, now: number): RlBaseModel {
    const path = req.path.trim();
    if (!path) throw badBody('field `path`: must not be blank');
    const stem = path.split(/[\\/]/).pop()?.replace(/\.folo$/i, '') || 'custom-checkpoint';
    const name = req.name?.trim() || stem;
    const id = shortId('omni', `${path}:${now}:${this.#nextId++}`);
    const model: RlBaseModel = {
      id: `omni:${id}`, source_id: id, kind: 'omni', name, arch: 'folo-omni-n',
      classes: ['target', 'hazard'], resolution: [64, 64], action_space: DEFAULT_ACTIONS,
      predict_reward_done: true, size_bytes: 12_400_000, created: iso(now), path, ready_for_direct_rl: true,
    };
    this.#registered.unshift(model);
    return structuredClone(model);
  }

  envs(q: RlEnvsQuery = {}): RlEnv[] {
    return this.#envs
      .filter((e) => (!q.source || e.source === q.source) && (!q.base_model_id || e.base_model_id === q.base_model_id) && (!q.difficulty || e.difficulty === q.difficulty))
      .sort(byCreatedDesc)
      .map((e) => structuredClone(e));
  }

  env(id: string): RlEnv {
    return structuredClone(mustFind(this.#envs, (e) => e.id === id, 'rl_env_not_found', `No RL environment '${id}'.`));
  }

  previewUrl(id: string, seed = 0, step = 0): string {
    const env = this.#envs.find((e) => e.id === id);
    return renderEnvPreviewDataUrl(env ?? { id, name: id, difficulty: 'medium', classes: ['actor', 'target'], resolution: [64, 64] }, seed, step);
  }

  createEnv(req: CreateRlEnvRequest, now: number): RlEnv {
    const specName = typeof req.spec?.name === 'string' ? req.spec.name.trim() : '';
    const name = req.name?.trim() || specName || `custom-env-${this.#nextId}`;
    const base = req.base_model_id ? this.#findBase(req.base_model_id) : null;
    const id = shortId('rlenv', `${name}:${now}:${this.#nextId++}`);
    const env: RlEnv = {
      id, name, description: req.rationale?.trim() || 'Custom procedural RL environment.',
      source: 'custom', difficulty: req.difficulty ?? 'medium',
      base_model_id: base?.id ?? null, base_model_kind: base?.kind ?? null,
      rationale: req.rationale ?? null, resolution: base?.resolution ?? [64, 64],
      fps: 15, max_steps: 120, action_space: base?.action_space ? structuredClone(base.action_space) : DEFAULT_ACTIONS,
      classes: base?.classes.length ? [...base.classes] : ['actor', 'target'],
      objectives: req.objectives ? structuredClone(req.objectives) : [{ kind: 'neural_reward', weight: 1.0 }],
      spec: structuredClone(req.spec), preview_url: `/api/rl/envs/${encodeURIComponent(id)}/preview`, created: iso(now),
    };
    this.#envs.unshift(env);
    return structuredClone(env);
  }

  generateEnvs(req: GenerateRlEnvsRequest, now: number): GenerateRlEnvsResponse {
    const resolved = resolveAvailableAgent(this.src.agents(), req.agent, req.model, req.effort);
    const base = this.#findBase(req.base_model_id);
    const count = req.count ?? 4;
    checkInt(count, 1, 12, 'field `count`: must be in 1..=12');
    const goal = req.goal.trim();
    const spreadKey = (req.difficulty_spread ?? 'curriculum').toLowerCase();
    const spread = DIFF_SPREAD[spreadKey] ?? DIFFICULTIES;
    const classes = base.classes.length ? base.classes.slice(0, 5) : ['actor', 'target', 'hazard'];
    const resolution: [number, number] = req.resolution ?? [Math.min(128, base.resolution[0]), Math.min(128, base.resolution[1])];
    const actionSpace = req.action_space ?? base.action_space ?? DEFAULT_ACTIONS;
    const generated: RlEnv[] = [];
    for (let i = 0; i < count; i++) {
      const arch = ARCHETYPES[i % ARCHETYPES.length]!;
      const difficulty = spread[Math.min(spread.length - 1, Math.floor((i * spread.length) / count))] ?? 'medium';
      const primary = classes[i % classes.length]!;
      const secondary = classes[(i + 1) % classes.length] ?? 'hazard';
      const id = shortId('rlenv', `${base.id}:${resolved.agent}:${goal}:${i}:${now}:${this.#nextId++}`);
      const name = `${arch.tag} ${i + 1} (${primary})`;
      const env: RlEnv = {
        id, name,
        description: `${arch.verb} ${primary} and ${secondary} for ${base.name}${goal ? ` — ${goal}` : ''}.`,
        source: 'agent', difficulty, base_model_id: base.id, base_model_kind: base.kind,
        goal: goal || null,
        rationale: `${AGENT_NAME[resolved.agent]} designed this ${difficulty} scenario to train ${arch.focus} on ${base.arch}.`,
        generated_by: { agent: resolved.agent, model: resolved.model, effort: resolved.effort },
        resolution, fps: 15, max_steps: 100 + i * 20, action_space: structuredClone(actionSpace),
        classes: [...classes],
        objectives: [
          { kind: 'approach', actor_class: primary, target_class: secondary, weight: 1.0 },
          ...(classes[2] ? [{ kind: 'avoid' as const, actor_class: primary, hazard_class: classes[2], min_dist_norm: 0.14, penalty: 1.5 }] : []),
        ],
        spec: { kind: 'procedural_2d', archetype: arch.tag, seed_offset: i, difficulty, classes },
        preview_url: `/api/rl/envs/${encodeURIComponent(id)}/preview`, created: iso(now + i),
      };
      this.#envs.unshift(env);
      generated.push(structuredClone(env));
    }
    const usage = agentCallUsage(resolved.agent, resolved.model, resolved.effort, 1, count, count * 3, goal.length, `${base.id}:${now}`, 220, 0);
    return {
      envs: generated,
      rationale: `${AGENT_NAME[resolved.agent]} synthesized a ${count}-environment ${spreadKey} suite tailored to ${base.name} (${base.kind}) covering ${classes.join(', ')}.`,
      usage,
    };
  }

  deleteEnv(id: string): void {
    const env = mustFind(this.#envs, (e) => e.id === id, 'rl_env_not_found', `No RL environment '${id}'.`);
    if (env.source === 'builtin') throw conflict('builtin_env', `Built-in environment '${env.name}' cannot be deleted.`);
    this.#envs = this.#envs.filter((e) => e.id !== id);
  }

  #progress(r: MockRlRunState, now: number): {
    status: RlRun['status']; phase: RlRunPhase; detail: string | null;
    iters: RlRunIteration[]; scores: RlEnvScore[]; meanReturn: number | null; bestReturn: number | null;
  } {
    const t = (r.stoppedAt ?? now) - r.startedAt;
    const totalIters = r.config.iterations;
    const prepEnd = r.stepMs;
    const adaptEnd = prepEnd + (r.needsAdapt && r.config.adapt_epochs > 0 ? r.stepMs : 0);
    const collectEnd = adaptEnd + r.stepMs;
    const trainEnd = collectEnd + totalIters * r.stepMs;
    const evalEnd = trainEnd + r.stepMs;

    const doneIters = t <= collectEnd ? 0 : Math.min(totalIters, Math.floor((t - collectEnd) / r.stepMs));
    const iters: RlRunIteration[] = [];
    let best: number | null = null;
    for (let i = 1; i <= doneIters; i++) {
      const frac = i / Math.max(1, totalIters);
      const jitter = ((hash(`${r.id}:iter:${i}`) % 11) - 5) * 0.14;
      const ret = r2(2.4 + 16.5 * (1 - Math.exp(-frac * 2.8)) + jitter);
      best = best === null ? ret : Math.max(best, ret);
      iters.push({
        iteration: i, total_iterations: totalIters,
        actor_loss: r3(0.42 * Math.exp(-frac * 1.9) + 0.04),
        critic_loss: r3(0.68 * Math.exp(-frac * 2.1) + 0.06),
        entropy: r3(clamp(1.35 - 0.55 * frac, 0.25, 1.6)),
        mean_return: ret, elapsed_s: r2((collectEnd + i * r.stepMs) / 1000),
      });
    }
    const latestRet = iters.at(-1)?.mean_return ?? null;
    const scores: RlEnvScore[] = doneIters > 0 ? r.config.env_ids.map((eid, idx) => ({
      env_id: eid, env_name: r.envNames[idx] ?? eid,
      mean_return: r2((latestRet ?? 0) + ((hash(`${r.id}:${eid}`) % 13) - 6) * 0.35),
      episodes: r.config.episodes_per_env,
    })) : [];

    if (r.failedError) return { status: 'failed', phase: 'failed', detail: r.failedError, iters, scores, meanReturn: latestRet, bestReturn: best };
    if (r.stoppedAt !== undefined) return { status: 'stopped', phase: 'stopped', detail: 'Stopped by user.', iters, scores, meanReturn: latestRet, bestReturn: best };
    if (t < prepEnd) return { status: 'running', phase: 'preparing_base', detail: `Loading weights from ${r.base.name}`, iters, scores, meanReturn: null, bestReturn: null };
    if (t < adaptEnd) return { status: 'running', phase: 'adapting_dynamics', detail: `Adapting world dynamics (${r.config.adapt_epochs} epoch${r.config.adapt_epochs === 1 ? '' : 's'})`, iters, scores, meanReturn: null, bestReturn: null };
    if (t < collectEnd) return { status: 'running', phase: 'collecting_episodes', detail: `Collecting ${r.config.episodes_per_env} episodes/env across ${r.config.env_ids.length} envs`, iters, scores, meanReturn: null, bestReturn: null };
    if (t < trainEnd) return { status: 'running', phase: 'training_rl', detail: `Iteration ${Math.max(1, doneIters)}/${totalIters} · Dyna ${r.config.dyna_rounds} rounds`, iters, scores, meanReturn: latestRet, bestReturn: best };
    if (t < evalEnd) return { status: 'running', phase: 'evaluating', detail: `Evaluating policy across ${r.config.env_ids.length} environments`, iters, scores, meanReturn: latestRet, bestReturn: best };
    this.#ensurePolicy(r, latestRet, r.startedAt + evalEnd);
    return { status: 'done', phase: 'done', detail: 'Policy checkpoint saved.', iters, scores, meanReturn: latestRet, bestReturn: best };
  }

  #ensurePolicy(r: MockRlRunState, meanReturn: number | null, finishedAt: number) {
    if (r.policyId) return;
    const pid = shortId('rlpol', `${r.id}:${finishedAt}`);
    r.policyId = pid;
    this.#policies.unshift({
      id: pid, name: `${r.name}-policy`, run_id: r.id,
      base_model_id: r.base.id, base_model_kind: r.base.kind, base_model_name: r.base.name,
      env_ids: [...r.config.env_ids], action_space: r.base.action_space ? structuredClone(r.base.action_space) : DEFAULT_ACTIONS,
      mean_return: meanReturn, size_bytes: Math.max(8_400_000, r.base.size_bytes + 1_200_000), created: iso(finishedAt),
    });
  }

  #serializeRun(r: MockRlRunState, now: number): RlRun {
    const p = this.#progress(r, now);
    const done = p.status === 'done' || p.status === 'stopped' || p.status === 'failed';
    return {
      id: r.id, name: r.name, status: p.status, phase: p.phase, phase_detail: p.detail,
      base_model_id: r.base.id, base_model_kind: r.base.kind, base_model_name: r.base.name,
      env_ids: [...r.config.env_ids], env_names: [...r.envNames], config: structuredClone(r.config),
      transfer: p.phase === 'queued' ? null : structuredClone(r.transfer),
      iteration: p.iters.length, total_iterations: r.config.iterations,
      mean_return: p.meanReturn, best_return: p.bestReturn, env_scores: p.scores,
      policy_id: r.policyId ?? null, error: r.failedError ?? null,
      created: iso(r.createdAt), started: iso(r.startedAt), finished: done ? iso(r.stoppedAt ?? now) : null,
    };
  }

  runs(now: number): RlRun[] { return this.#runs.map((r) => this.#serializeRun(r, now)).sort(byCreatedDesc); }
  run(id: string, now: number): RlRun { return this.#serializeRun(mustFind(this.#runs, (r) => r.id === id, 'rl_run_not_found', `No RL run '${id}'.`), now); }

  createRun(cfg: RlRunConfig, now: number): RlRun {
    const base = this.#findBase(cfg.base_model_id);
    if (!cfg.env_ids?.length) throw badBody('field `env_ids`: select at least one RL environment');
    const envNames = cfg.env_ids.map((id) => this.env(id).name);
    const preset: RlPreset = cfg.preset ?? 'balanced';
    const iterations = cfg.iterations ?? PRESET_ITER_DEFAULTS[preset];
    checkInt(iterations, 1, 500, 'field `iterations`: must be in 1..=500');
    const id = shortId('rlrun', `${base.id}:${now}:${this.#nextId++}`);
    const name = cfg.name?.trim() || `${base.name}-rl-${this.#nextId}`;
    const needsAdapt = !base.ready_for_direct_rl;
    const totalTensors = 56;
    const loadedTensors = base.kind === 'detect' ? 36 : base.kind === 'world' ? 44 : base.kind === 'omni' ? 52 : 56;
    const note =
      base.kind === 'detect' ? 'Transferred vision backbone weights; initialized world dynamics & actor-critic heads.'
        : base.kind === 'world' ? 'Transferred world dynamics backbone; initialized detection prior & actor-critic heads.'
        : base.kind === 'omni' ? 'Loaded unified Omni weights directly; initialized actor-critic heads.'
        : 'Resumed full Omni-RL actor-critic policy weights.';
    const state: MockRlRunState = {
      id, name, base, envNames, createdAt: now, startedAt: now,
      stepMs: this.#fastTicks ? 25 : 220,
      needsAdapt,
      transfer: { source_task: base.kind, loaded_tensors: loadedTensors, total_tensors: totalTensors, note },
      config: {
        name, base_model_id: base.id, env_ids: [...cfg.env_ids], preset, iterations,
        episodes_per_env: cfg.episodes_per_env ?? 4, dyna_rounds: cfg.dyna_rounds ?? 2,
        horizon: cfg.horizon ?? 6, batch_size: cfg.batch_size ?? 8,
        adapt_epochs: cfg.adapt_epochs ?? (needsAdapt ? 2 : 0),
        device: cfg.device ?? 'auto', amp: !!cfg.amp, ranked: !!cfg.ranked, seed: cfg.seed ?? 42,
        ...(cfg.objectives?.length ? { objectives: structuredClone(cfg.objectives) } : {}),
      },
      lastEmittedPhase: null, lastEmittedIter: 0, emittedEval: false, emittedTerminal: false,
    };
    this.#runs.unshift(state);
    return this.#serializeRun(state, now);
  }

  stopRun(id: string, now: number): RlRun {
    const r = mustFind(this.#runs, (x) => x.id === id, 'rl_run_not_found', `No RL run '${id}'.`);
    const cur = this.#progress(r, now);
    if (cur.status !== 'running' && cur.status !== 'queued') throw conflict('rl_run_not_running', `RL run '${r.name}' is already ${cur.status}.`);
    r.stoppedAt = now;
    this.tickRun(id, now);
    return this.#serializeRun(r, now);
  }

  deleteRun(id: string, now: number): void {
    const r = mustFind(this.#runs, (x) => x.id === id, 'rl_run_not_found', `No RL run '${id}'.`);
    const cur = this.#progress(r, now);
    if (cur.status === 'running' || cur.status === 'queued') throw conflict('rl_run_active', `RL run '${r.name}' is ${cur.status}.`, 'Stop it first.');
    this.#runs = this.#runs.filter((x) => x.id !== id);
  }

  runMetrics(id: string, now: number): RlRunMetrics {
    const r = mustFind(this.#runs, (x) => x.id === id, 'rl_run_not_found', `No RL run '${id}'.`);
    const p = this.#progress(r, now);
    return { run_id: r.id, iterations: p.iters, env_scores: p.scores };
  }

  subscribeRun(id: string, h: RlEventHandlers) { return this.#hub.subscribe(id, h); }

  tickRun(id: string, now: number): void {
    const r = this.#runs.find((x) => x.id === id);
    if (!r) return;
    const p = this.#progress(r, now);
    if (p.phase !== r.lastEmittedPhase) {
      r.lastEmittedPhase = p.phase;
      this.#hub.emit(id, (h) => h.phase?.({ phase: p.phase, detail: p.detail, transfer: r.transfer }));
    }
    while (r.lastEmittedIter < p.iters.length) {
      const iter = p.iters[r.lastEmittedIter++]!;
      this.#hub.emit(id, (h) => h.iteration?.(iter));
    }
    if ((p.phase === 'evaluating' || p.phase === 'done') && !r.emittedEval && p.scores.length) {
      r.emittedEval = true;
      this.#hub.emit(id, (h) => h.env_eval?.({ iteration: p.iters.length, scores: p.scores }));
    }
    if (!r.emittedTerminal) {
      if (p.status === 'done') {
        r.emittedTerminal = true;
        this.#hub.emit(id, (h) => h.done?.({ mean_return: p.meanReturn, best_return: p.bestReturn, policy_id: r.policyId ?? null }));
      } else if (p.status === 'stopped') {
        r.emittedTerminal = true;
        this.#hub.emit(id, (h) => h.stopped?.({}));
      } else if (p.status === 'failed') {
        r.emittedTerminal = true;
        this.#hub.emit(id, (h) => h.failed?.({ error: r.failedError ?? 'RL run failed' }));
      }
    }
  }

  policies(): RlPolicy[] { return this.#policies.map((p) => structuredClone(p)).sort(byCreatedDesc); }
  deletePolicy(id: string): void {
    mustFind(this.#policies, (p) => p.id === id, 'rl_policy_not_found', `No RL policy '${id}'.`);
    this.#policies = this.#policies.filter((p) => p.id !== id);
  }
}
