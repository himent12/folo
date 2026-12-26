// @vitest-environment happy-dom
// End-to-end route tests for `#/rl` (FOLO Studio RL: base models, AI agent env generation, live multi-env RL runs & policies).
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { RlEventHandlers } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { RL_FEATURE, type GenerateRlEnvsResponse, type RlBaseModel, type RlRun, type RlRunIteration, type RlRunMetrics } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import Model from '../Model';
import Rl from '../Rl';
import { btn, click, deferred, fireKey, flushMicro, openRoute, q, qa, teardownRoute, textOf, typeIn, until } from '../routeTestHarness.testing';
import World from '../World';
import LiveRunMonitor from './LiveRunMonitor';

afterEach(teardownRoute);

async function openRl(api: MockApi | 'normal', ready: string) {
  const { target } = openRoute('/rl', () => <Rl />, { api, features: [RL_FEATURE] });
  await until(() => qa('[data-base-model]', target).length >= 3, ready);
  return target;
}

async function monitor(api: MockApi, run: RlRun, ready: string) {
  const closeSpy = vi.fn(), onRefresh = vi.fn();
  let handlers: RlEventHandlers | null = null;
  vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => {
    handlers = h;
    return closeSpy;
  });
  const { target } = openRoute('/rl', () => <LiveRunMonitor run={run} onRefresh={onRefresh} />, { api, features: [RL_FEATURE] });
  await until(() => handlers !== null, ready);
  return { target, events: () => handlers!, closeSpy, onRefresh };
}

describe('FOLO Studio RL (#/rl)', () => {
  it.each(['keep', 'edit'] as const)('waits for the full selection after a gallery refresh failure (%s picks)', async (action) => {
    const api = new MockApi('normal', 0);
    const generation = vi.spyOn(api, 'generateRlEnvs');
    const launch = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api, 'base models ready');
    const pick = (id: string) => q<HTMLButtonElement>(`[data-rl-env-id="${id}"] [role="checkbox"]`, target);
    const start = () => btn(target, 'Start RL training');
    const old = 'rlenv_seed_occl';
    click(await until(() => pick(old), 'existing environment'));
    vi.spyOn(api, 'rlEnvs').mockRejectedValueOnce(new Error('Gallery unavailable'));
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2');
    click(btn(target, 'Generate 2 environments'));
    await until(() => q('[data-rl-suite-summary]', target), 'generation succeeded');
    expect(start().disabled).toBe(true);
    expect(textOf(target)).toContain('1 of 3 selected environments loaded');
    await until(() => textOf(target).includes('Could not refresh RL environments'), 'gallery retry');
    expect(start().disabled).toBe(true);
    expect(btn(target, /^Select all generated/).disabled).toBe(true);
    expect(launch).not.toHaveBeenCalled();

    const { envs } = await generation.mock.results[0]!.value;
    const first = envs[0]!.id, second = envs[1]!.id;
    if (action === 'edit') click(pick(old)!);
    click(btn(target, 'Retry'));
    await until(() => pick(first) && pick(second), 'generated environments loaded');
    expect(btn(target, /^Select all generated/).disabled).toBe(false);
    if (action === 'edit') click(pick(first)!);
    const expected = action === 'edit' ? [second] : [old, first, second];
    expect(textOf(target)).toContain(action === 'edit' ? '1 environment queued for training' : '3 environments queued for training');
    expect(start().disabled).toBe(false);
    click(start());
    expect(launch.mock.calls[0]![0].env_ids.toSorted()).toEqual(expected.toSorted());
  });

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

    const target = await openRl('normal', 'base model cards');
    const ids = qa<HTMLElement>('[data-base-model]', target).map((el) => el.dataset.baseModel ?? '');
    for (const prefix of ['detect:', 'world:', 'omni:', 'omni-rl:']) {
      expect(ids.some((id) => id.startsWith(prefix)), prefix).toBe(true);
    }

    // Clicking a Vision Detector shows the weight-transfer + dynamics adaptation badge
    const detectCard = q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!;
    expect(textOf(detectCard)).toContain('Transfer weights and adapt dynamics');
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
    const target = await openRl(api, 'base models loaded');
    await until(() => qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target).length === 3, 'all 3 agents loaded');

    // Switch across Codex, Antigravity, and Claude Code; generate with Codex
    const agentRadios = qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target);
    expect(agentRadios.map((r) => textOf(r))).toEqual(['Claude Code', 'Codex', 'Antigravity']);
    for (const name of ['Antigravity', 'Codex']) {
      const radio = agentRadios.find((r) => textOf(r) === name)!;
      click(radio);
      expect(radio.getAttribute('aria-checked'), name).toBe('true');
    }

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

  it.each(['change base', 'edit selection', 'leave and return'] as const)(
    'keeps late environments in the gallery without changing the training selection (%s)',
    async (action) => {
      const api = new MockApi('normal', 0);
      const held = deferred(), generate = api.generateRlEnvs.bind(api);
      const submitted = vi.spyOn(api, 'generateRlEnvs').mockImplementation(async (req) => {
        await held.promise;
        return generate(req);
      });
      const launch = vi.spyOn(api, 'createRlRun');
      const target = await openRl(api, 'base models ready');
      const cards = () => qa('[data-rl-env-id]', target);
      const pick = await until(() => q<HTMLButtonElement>('[data-rl-env-id="rlenv_seed_occl"] [role="checkbox"]', target), 'environment ready');
      const initialCount = cards().length;
      if (action !== 'edit selection') click(pick);
      typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2');
      click(btn(target, 'Generate 2 environments'));
      expect(submitted).toHaveBeenCalledOnce();

      if (action === 'change base') click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', target)!);
      else if (action === 'edit selection') click(pick);
      else {
        click(btn(target, /^Policies/));
        await until(() => q('[data-rl-tab="policies"]', target), 'policies');
        click(btn(target, 'Studio'));
        await until(() => q('[data-rl-tab="studio"]', target), 'back in Studio');
      }
      held.resolve();
      await until(() => cards().length === initialCount + 2, 'saved environments appear');
      expect(qa('[data-rl-env-id].selected', target).map((el) => el.getAttribute('data-rl-env-id'))).toEqual(['rlenv_seed_occl']);
      expect(toast.items.some((t) => String(t.detail).includes('Selected automatically'))).toBe(false);
      if (action !== 'edit selection') expect(q('[data-rl-suite-summary]', target)).toBeNull();
      click(btn(target, 'Start RL training'));
      expect(launch.mock.calls[0]![0].env_ids).toEqual(['rlenv_seed_occl']);
    },
  );

  it('keeps the launch selection when checkpoint registration and generation finish in the same turn', async () => {
    const api = new MockApi('normal', 0);
    const register = api.registerRlBaseModel.bind(api), generate = api.generateRlEnvs.bind(api);
    const checkpoint = deferred<RlBaseModel>(), batch = deferred<GenerateRlEnvsResponse>();
    const registration = vi.spyOn(api, 'registerRlBaseModel').mockReturnValueOnce(checkpoint.promise);
    const generation = vi.spyOn(api, 'generateRlEnvs').mockReturnValueOnce(batch.promise);
    const launch = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api, 'base models ready');
    click(await until(() => q<HTMLButtonElement>('[data-rl-env-id="builtin_arena_chase"] [role="checkbox"]', target), 'arena ready'));
    click(btn(target, 'Generate 4 environments'));
    click(btn(target, 'Register .folo checkpoint'));
    typeIn(q<HTMLInputElement>('#rl-reg-path', target)!, 'replacement.folo');
    click(btn(target, 'Register checkpoint'));

    const suite = await generate(generation.mock.calls[0]![0]);
    const model = await register(registration.mock.calls[0]![0]);
    // Queue both continuations before registration can schedule the form's cleanup.
    checkpoint.resolve(model);
    batch.resolve(suite);
    await until(() => q(`[data-base-model="${model.id}"][aria-checked="true"]`, target), 'registered checkpoint selected');
    await until(() => q(`[data-rl-env-id="${suite.envs[0]!.id}"]`, target), 'old batch in gallery');
    click(btn(target, 'Start RL training'));
    expect(launch.mock.calls[0]![0]).toMatchObject({ base_model_id: model.id, env_ids: ['builtin_arena_chase'] });
    expect(toast.items.some((t) => String(t.detail).includes('Selected automatically'))).toBe(false);
  });

  it('ignores a late failure while generating for a newly selected model', async () => {
    const api = new MockApi('normal', 0);
    const first = deferred(), second = deferred(), generate = api.generateRlEnvs.bind(api);
    const spy = vi.spyOn(api, 'generateRlEnvs')
      .mockImplementationOnce(async () => { await first.promise; throw new Error('Old suite failed'); })
      .mockImplementationOnce(async (req) => { await second.promise; return generate(req); });
    const target = await openRl(api, 'base models ready');
    const submit = () => btn(target, 'Generate 4 environments');
    click(submit());
    click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', target)!);
    click(submit());
    expect(spy).toHaveBeenCalledTimes(2);
    first.resolve();
    await flushMicro();
    expect(textOf(target)).not.toContain('Old suite failed');
    expect(submit().disabled).toBe(true);
    second.resolve();
    await until(() => qa('[data-rl-env-id].selected', target).length === 4, 'new batch selected');
    expect(submit().disabled).toBe(false);
  });

  it('launches multi-env RL training, streams live SSE phase/iteration/eval/done progress, and creates a reusable RL policy', async () => {
    const api = new MockApi('normal', 0);
    const createRunSpy = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api, 'base models ready');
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
    const queuedRun: RlRun = {
      ...(await api.rlRuns())[0]!,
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
    const { target, events, closeSpy, onRefresh } = await monitor(api, queuedRun, 'subscribed to rlRunEvents');
    expect(textOf(q('.badge', target))).toBe('Queued');
    expect(rlMetricsSpy).toHaveBeenCalledTimes(1);

    // Server emits `event: status` when mark_running() starts the run
    events().status?.({ status: 'running', error: null });
    await until(() => textOf(q('.badge', target)) === 'Running', 'badge transitions from Queued to Running');

    // Live iteration 1 arrives, then SSE reconnects with overlapping iteration 1 + new iteration 2
    events().iteration?.(mkIter(1, 5.5));
    await until(() => textOf(target).includes('1 / 3 iterations'), 'live iteration 1 recorded');

    currentRun = { ...queuedRun, status: 'running', phase: 'training_rl', iteration: 2, mean_return: 9.25, best_return: 9.25 };
    currentMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25)], env_scores: [] };
    events().reconnect?.();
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
    events().status?.({ status: 'completed', error: null });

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
    const runningRun: RlRun = {
      ...(await api.rlRuns())[0]!,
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
      const { target, events } = await monitor(api, runningRun, `subscribed (${kind})`);
      const heading = () => textOf(q('.prog-head', target));
      expect(heading()).toContain('Dyna round 2/2');
      if (kind === 'done') events().done?.({ mean_return: 11.2, best_return: 11.2, policy_id: 'rlpol_done_clear' });
      else events().stopped?.({});
      await until(() => heading().includes(kind === 'done' ? 'Done' : 'Stopped'), `${kind} clears phaseDetail`);
      expect(heading(), kind).not.toContain('Dyna round 2/2');
      teardownRoute();
    }
  });

  it('selects RL runs with Enter or Space on the row without triggering from nested action buttons', async () => {
    const api = new MockApi('normal', 0);
    const created = await api.createRlRun({
      name: 'second-keyboard-run',
      base_model_id: 'omni:omni_arena_n',
      env_ids: ['builtin_arena_chase'],
      iterations: 500,
    });
    const { target } = openRoute('/rl?tab=runs', () => <Rl />, { api, features: [RL_FEATURE] });
    await until(() => qa('[data-rl-tab="runs"] tbody tr', target).length === 2, 'two rl runs loaded');
    const rows = () => qa<HTMLTableRowElement>('[data-rl-tab="runs"] tbody tr', target);
    const monitorId = () => q('[data-rl-run-monitor]', target)?.getAttribute('data-rl-run-monitor');

    expect(monitorId()).toBe(created.id);
    expect(rows()[0]!.getAttribute('aria-selected')).toBe('true');

    // Pressing Enter on the second row selects it and updates LiveRunMonitor
    rows()[1]!.focus();
    fireKey(rows()[1]!, 'Enter');
    await until(() => monitorId() === 'rlrun_seed_1', 'Enter selects second run');
    expect(rows()[1]!.getAttribute('aria-selected')).toBe('true');

    // Modified Enter does not hijack selection
    rows()[0]!.focus();
    expect(fireKey(rows()[0]!, 'Enter', { ctrlKey: true }).defaultPrevented).toBe(false);
    expect(monitorId()).toBe('rlrun_seed_1');

    // Pressing Space on the first row selects it back and prevents default page scroll
    rows()[0]!.focus();
    expect(fireKey(rows()[0]!, ' ').defaultPrevented).toBe(true);
    await until(() => monitorId() === created.id, 'Space selects first run');
    expect(rows()[0]!.getAttribute('aria-selected')).toBe('true');

    // Pressing Enter or Space on a nested button inside row 0 must not select row 0 or suppress activation
    rows()[1]!.focus();
    fireKey(rows()[1]!, 'Enter');
    await until(() => monitorId() === 'rlrun_seed_1', 'switched back to seed run');
    const stopBtn = btn(rows()[0]!, 'Stop');
    stopBtn.focus();
    expect(fireKey(stopBtn, 'Enter').defaultPrevented).toBe(false);
    expect(fireKey(stopBtn, ' ').defaultPrevented).toBe(false);
    await flushMicro();
    expect(monitorId()).toBe('rlrun_seed_1');

    // Compact phone status badge is rendered inside the Run cell while standalone Status column hides on phone
    expect(qa('[data-rl-tab="runs"] thead th.hide-sm', target).some((th) => textOf(th) === 'Status')).toBe(true);
    expect(rows()[0]!.children[1]!.classList.contains('hide-sm')).toBe(true);
    expect(q('.phone-status', rows()[0]!)).not.toBeNull();
  });
});
