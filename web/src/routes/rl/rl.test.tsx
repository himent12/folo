// @vitest-environment happy-dom
// End-to-end route tests for `#/rl` (FOLO Studio RL: base models, AI agent env generation, live multi-env RL runs & policies).
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { RlEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { RL_FEATURE, type RlRun, type RlRunIteration, type RlRunMetrics } from '$lib/api/types';
import Model from '../Model';
import Rl from '../Rl';
import { btn, click, fireKey, openRoute, q, qa, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import World from '../World';
import LiveRunMonitor from './LiveRunMonitor';

afterEach(teardownRoute);

describe('FOLO Studio RL (#/rl)', () => {
  it('keeps one tab stop and moves selection and focus within the filtered base models', async () => {
    const { target } = openRoute('/rl', () => <Rl />, { api: 'normal', features: [RL_FEATURE] });
    const cards = () => qa<HTMLButtonElement>('[data-base-model]', target);
    const stops = () => cards().filter((card) => card.tabIndex === 0).map((card) => card.dataset.baseModel);
    const selected = () => q<HTMLButtonElement>('[data-base-model][aria-checked="true"]', target);
    await until(() => selected(), 'first model selected');
    expect(stops()).toEqual([selected()!.dataset.baseModel]);
    selected()!.focus();
    fireKey(selected()!, 'ArrowRight');
    await until(() => selected() === cards()[1], 'next model selected');
    expect(document.activeElement).toBe(selected());
    expect(stops()).toEqual([selected()!.dataset.baseModel]);
    click(btn(target, 'Vision'));
    expect(selected()).toBeNull();
    expect(stops()).toEqual([cards()[0]!.dataset.baseModel]);
    cards()[0]!.focus();
    fireKey(cards()[0]!, 'ArrowUp');
    await until(() => selected() === cards().at(-1), 'wrap to last filtered model');
    expect(document.activeElement).toBe(selected());
    expect(stops()).toEqual([selected()!.dataset.baseModel]);
    expect(selected()!.dataset.baseModel).toMatch(/^detect:/);
  });

  it('renders base models across detect, world, omni, and omni-rl, and gates unsupported servers', async () => {
    const { target: tNo } = openRoute('/rl', () => <Rl />, { api: 'no-rl' });
    await until(() => textOf(tNo).includes('Reinforcement learning is not enabled on this server'), 'unsupported rl');
    expect(q('[role="tablist"]', tNo)).toBeNull();

    const { target } = openRoute('/rl', () => <Rl />, { api: 'normal', features: [RL_FEATURE] });
    await until(() => qa('[data-base-model]', target).length >= 3, 'base model cards');
    const ids = qa<HTMLElement>('[data-base-model]', target).map((el) => el.dataset.baseModel ?? '');
    expect(ids.some((id) => id.startsWith('detect:'))).toBe(true);
    expect(ids.some((id) => id.startsWith('world:'))).toBe(true);
    expect(ids.some((id) => id.startsWith('omni:'))).toBe(true);
    expect(ids.some((id) => id.startsWith('omni-rl:'))).toBe(true);

    // Clicking a Vision Detector shows the weight-transfer + dynamics adaptation badge
    const detectCard = q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!;
    click(detectCard);
    await until(() => detectCard.getAttribute('aria-checked') === 'true', 'detect selected');
    expect(textOf(target)).toContain('Auto weight-transfer + dynamics adaptation → RL');
  });

  it('pre-selects the base model from ?base=detect:<id> and surfaces RL this model links on Model and World screens', async () => {
    const api = new MockApi('normal', 0);
    const models = await api.models();
    const targetDetect = models[0]!;
    const { target } = openRoute(`/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}`, () => <Rl />, { api, features: [RL_FEATURE] });
    const card = await until(() => q<HTMLButtonElement>(`[data-base-model="detect:${targetDetect.id}"]`, target), 'pre-selected detect card');
    await until(() => card.getAttribute('aria-checked') === 'true', 'pre-selected aria-checked');
    expect(textOf(target)).toContain(`Selected: ${targetDetect.name}`);

    // Model detail screen shows BOTH "Compare" (#1111) and "RL this model" linking to #/rl?base=detect:<id>
    const { target: tModel } = openRoute(`/models/${targetDetect.id}`, () => <Model />, { api, features: [RL_FEATURE] });
    const modelRlLink = await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}"]`, tModel), 'model rl button');
    expect(textOf(modelRlLink)).toContain('RL this model');
    const modelCompareLink = q<HTMLAnchorElement>(`a[href="#/models/compare?ids=${encodeURIComponent(targetDetect.id)}"]`, tModel);
    expect(modelCompareLink).not.toBeNull();
    expect(textOf(modelCompareLink)).toContain('Compare');

    // World Models tab shows "RL this model" links for non-VAE world models
    const worldModels = (await api.worldModels()).filter((m) => m.imgsz > 0);
    const { target: tWorld } = openRoute('/world?tab=models', () => <World />, { api, features: ['world_models', RL_FEATURE] });
    const worldRlLink = await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`world:${worldModels[0]!.id}`)}"]`, tWorld), 'world rl link');
    expect(worldRlLink).not.toBeNull();
  });

  it('generates tailored RL environments using Codex, Antigravity, or Claude Code, previews & re-seeds them, and auto-selects them', async () => {
    const api = new MockApi('normal', 0);
    const genSpy = vi.spyOn(api, 'generateRlEnvs');
    const { target } = openRoute('/rl', () => <Rl />, { api, features: [RL_FEATURE] });
    await until(() => qa('[data-base-model]', target).length >= 3, 'base models loaded');
    await until(() => qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target).length === 3, 'all 3 agents loaded');

    // Switch across Codex, Antigravity, and Claude Code; generate with Codex
    const agentRadios = qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target);
    expect(agentRadios.map((r) => textOf(r))).toEqual(['Claude Code', 'Codex', 'Antigravity']);
    click(agentRadios.find((r) => textOf(r) === 'Antigravity')!);
    expect(agentRadios.find((r) => textOf(r) === 'Antigravity')!.getAttribute('aria-checked')).toBe('true');
    click(agentRadios.find((r) => textOf(r) === 'Codex')!);
    expect(agentRadios.find((r) => textOf(r) === 'Codex')!.getAttribute('aria-checked')).toBe('true');

    // Enter goal and set environment count to 3
    typeIn(q<HTMLTextAreaElement>('#rl-env-goal', target)!, 'Master fast evasion with moving decoys');
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '3');

    const beforeCount = qa('[data-rl-env-id]', target).length;
    click(btn(target, 'Generate 3 environments'));

    await until(() => genSpy.mock.calls.length === 1, 'generateRlEnvs called');
    expect(genSpy.mock.calls[0]![0]).toMatchObject({
      agent: 'codex',
      goal: 'Master fast evasion with moving decoys',
      count: 3,
      difficulty_spread: 'curriculum',
    });

    await until(() => qa('[data-rl-env-id]', target).length === beforeCount + 3, '3 new env cards added');
    await until(() => q('[data-rl-suite-summary]', target) !== null, 'suite rationale shown');
    expect(textOf(q('[data-rl-suite-summary]', target))).toContain('Codex synthesized a 3-environment curriculum suite');

    // Newly generated environments are automatically selected and render previews
    const selectedCards = qa('[data-rl-env-id].selected', target);
    expect(selectedCards.length).toBe(3);
    const firstCard = selectedCards[0]!;
    const img = q<HTMLImageElement>('img', firstCard)!;
    const src0 = img.src;
    expect(src0).toContain('data:image/svg+xml');
    click(btn(firstCard, 'Re-seed'));
    await until(() => q<HTMLImageElement>('img', firstCard)!.src !== src0, 'preview re-seeded');
  });

  it('launches multi-env RL training, streams live SSE phase/iteration/eval/done progress, and creates a reusable RL policy', async () => {
    const api = new MockApi('normal', 0);
    const createRunSpy = vi.spyOn(api, 'createRlRun');
    const { target } = openRoute('/rl', () => <Rl />, { api, features: [RL_FEATURE] });
    await until(() => qa('[data-base-model]', target).length >= 3, 'base models ready');
    await until(() => qa('[data-rl-env-id]', target).length >= 3, 'envs ready');

    // Select a Vision Detector so Adapt epochs shows up, then generate 2 envs
    click(q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!);
    await until(() => q('#rl-adapt', target) !== null, 'adapt epochs input visible for detect base');

    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2');
    click(btn(target, 'Generate 2 environments'));
    await until(() => qa('[data-rl-env-id].selected', target).length === 2, '2 generated envs selected');

    // Use Fast preset with 3 iterations so live SSE finishes rapidly, and verify dyna_rounds enforces 1..=100
    const dynaInput = q<HTMLInputElement>('#rl-dyna', target)!;
    expect(dynaInput.min).toBe('1');
    expect(dynaInput.max).toBe('100');
    typeIn(dynaInput, '0');
    typeIn(q<HTMLInputElement>('#rl-iters', target)!, '3');
    click(btn(target, 'Start RL training'));

    await until(() => createRunSpy.mock.calls.length === 1, 'createRlRun called');
    expect(createRunSpy.mock.calls[0]![0].env_ids.length).toBe(2);
    expect(createRunSpy.mock.calls[0]![0].dyna_rounds).toBe(2);

    // Live monitor tracks transfer badge, iterations, per-env scores, and finishes with a saved policy
    await until(() => q('[data-rl-run-monitor]', target) !== null, 'live run monitor mounted');
    await until(() => textOf(q('[data-rl-run-monitor]', target)).includes('Transferred'), 'transfer summary badge');
    await until(() => textOf(q('[data-rl-run-monitor]', target)).includes('Continue RL'), 'run finished with policy');
    expect(textOf(q('[data-rl-run-monitor]', target))).toContain('Per-environment evaluation return');

    // Policies tab lists the newly created policy
    click(btn(target, /^Policies/));
    await until(() => q('[data-rl-tab="policies"]', target) !== null, 'policies tab shown');
    const policies = await api.rlPolicies();
    expect(policies.length).toBeGreaterThanOrEqual(2);
    expect(textOf(target)).toContain(policies[0]!.name);
  });

  it('handles queued -> running -> completed SSE status events, reconnect deduplication, and closes SSE on terminal status', async () => {
    const api = new MockApi('normal', 0);
    const seedRun = (await api.rlRuns())[0]!;
    const queuedRun: RlRun = {
      ...seedRun,
      id: 'rlrun_queued_sse',
      name: 'queued-sse-run',
      status: 'queued',
      phase: 'queued',
      phase_detail: 'Waiting in FIFO queue',
      iteration: 0,
      total_iterations: 3,
      mean_return: null,
      best_return: null,
      env_scores: [],
      policy_id: null,
      error: null,
      finished: null,
    };
    const mkIter = (i: number, ret: number): RlRunIteration => ({
      iteration: i,
      total_iterations: 3,
      actor_loss: 0.25 / i,
      critic_loss: 0.35 / i,
      entropy: 0.9,
      mean_return: ret,
      elapsed_s: i * 1.1,
    });
    let currentRun: RlRun = queuedRun;
    let currentMetrics: RlRunMetrics = { run_id: queuedRun.id, iterations: [], env_scores: [] };

    const rlRunSpy = vi.spyOn(api, 'rlRun').mockImplementation(async () => structuredClone(currentRun));
    const rlMetricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(currentMetrics));
    let handlers: RlEventHandlers | null = null;
    const closeSpy = vi.fn();
    vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => {
      handlers = h;
      return closeSpy;
    });

    const onRefresh = vi.fn();
    const { target } = openRoute('/rl', () => <LiveRunMonitor run={queuedRun} onRefresh={onRefresh} />, { api, features: [RL_FEATURE] });
    await until(() => handlers !== null, 'subscribed to rlRunEvents');
    expect(textOf(q('.badge', target))).toBe('Queued');
    expect(rlMetricsSpy).toHaveBeenCalledTimes(1);

    // Server emits `event: status` when mark_running() starts the run
    handlers!.status?.({ status: 'running', error: null });
    await until(() => textOf(q('.badge', target)) === 'Running', 'badge transitions from Queued to Running');

    // Live iteration 1 arrives, then SSE reconnects with overlapping iteration 1 + new iteration 2
    handlers!.iteration?.(mkIter(1, 5.5));
    await until(() => textOf(target).includes('1 / 3 iterations'), 'live iteration 1 recorded');

    currentRun = { ...queuedRun, status: 'running', phase: 'training_rl', iteration: 2, mean_return: 9.25, best_return: 9.25 };
    currentMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25)], env_scores: [] };
    handlers!.reconnect?.();
    await until(() => textOf(target).includes('2 / 3 iterations'), 'reconnect reconciles and deduplicates iterations');
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(rlRunSpy).toHaveBeenCalledTimes(1);
    expect(rlMetricsSpy).toHaveBeenCalledTimes(2);
    expect(closeSpy).not.toHaveBeenCalled();

    // Run finishes during lag/reconnect: server emits only terminal `event: status` (`completed`)
    currentRun = {
      ...queuedRun,
      status: 'done',
      phase: 'done',
      phase_detail: null,
      iteration: 3,
      mean_return: 14.8,
      best_return: 14.8,
      env_scores: [{ env_id: 'builtin_arena_chase', env_name: 'Arena Chase', mean_return: 14.8, episodes: 4 }],
      policy_id: 'rlpol_finished_sse',
    };
    currentMetrics = {
      run_id: queuedRun.id,
      iterations: [mkIter(1, 5.5), mkIter(2, 9.25), mkIter(3, 14.8)],
      env_scores: currentRun.env_scores,
    };
    handlers!.status?.({ status: 'completed', error: null });

    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(onRefresh).toHaveBeenCalledTimes(1);
    await until(() => textOf(target).includes('Continue RL'), 'terminal status reconciles policy_id from rlRun');
    expect(textOf(q('.badge', target))).toBe('Done');
    expect(textOf(target)).toContain('3 / 3 iterations');
    expect(textOf(target)).toContain('Arena Chase');
    expect(rlRunSpy).toHaveBeenCalledTimes(2);
    expect(rlMetricsSpy).toHaveBeenCalledTimes(3);
  });

  it('clears stale phaseDetail when terminal done or stopped SSE events arrive', async () => {
    const api = new MockApi('normal', 0);
    const seedRun = (await api.rlRuns())[0]!;
    const runningRun: RlRun = {
      ...seedRun,
      id: 'rlrun_terminal_detail',
      name: 'terminal-detail-run',
      status: 'running',
      phase: 'training_rl',
      phase_detail: 'Dyna round 2/2',
      iteration: 2,
      total_iterations: 4,
      policy_id: null,
      error: null,
      finished: null,
    };

    for (const kind of ['done', 'stopped'] as const) {
      let handlers: RlEventHandlers | null = null;
      vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => {
        handlers = h;
        return () => {};
      });
      const { target } = openRoute('/rl', () => <LiveRunMonitor run={runningRun} onRefresh={() => {}} />, { api, features: [RL_FEATURE] });
      await until(() => handlers !== null, `subscribed (${kind})`);
      expect(textOf(q('.prog-head', target))).toContain('Dyna round 2/2');
      if (kind === 'done') {
        handlers!.done?.({ mean_return: 11.2, best_return: 11.2, policy_id: 'rlpol_done_clear' });
        await until(() => textOf(q('.prog-head', target)).includes('Done'), 'done clears phaseDetail');
        expect(textOf(q('.prog-head', target))).not.toContain('Dyna round 2/2');
      } else {
        handlers!.stopped?.({});
        await until(() => textOf(q('.prog-head', target)).includes('Stopped'), 'stopped clears phaseDetail');
        expect(textOf(q('.prog-head', target))).not.toContain('Dyna round 2/2');
      }
      teardownRoute();
    }
  });
});
