// @vitest-environment happy-dom
// End-to-end route tests for `#/rl` (FOLO Studio RL: base models, AI agent env generation, live multi-env RL runs & policies).
import { flush, signal } from 'fw';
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
  const runSig = signal(run);
  let handlers: RlEventHandlers | null = null;
  const eventsSpy = vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => {
    handlers = h;
    return closeSpy;
  });
  const { target } = openRoute('/rl', () => <LiveRunMonitor run={runSig.get()} onRefresh={onRefresh} />, { api, features: [RL_FEATURE] });
  await until(() => handlers !== null, ready);
  const setRun = (next: RlRun) => { runSig.set(next); flush(); };
  return { target, events: () => handlers!, eventsSpy, closeSpy, onRefresh, setRun };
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

  it('reconciles external props.run updates without resetting SSE/iterations and closes SSE on terminal transitions', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    const runningRun: RlRun = {
      ...seed,
      id: 'rlrun_ext_reconcile',
      name: 'ext-reconcile-run',
      status: 'running',
      phase: 'training_rl',
      phase_detail: 'Dyna round 1/2',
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
      actor_loss: 0.2 / i,
      critic_loss: 0.3 / i,
      entropy: 0.85,
      mean_return: ret,
      elapsed_s: i * 1.0,
    });
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: runningRun.id, iterations: [], env_scores: [] });
    const { target, events, eventsSpy, closeSpy, onRefresh, setRun } = await monitor(api, runningRun, 'subscribed');

    // Stream two live iterations so sparklines mount
    events().iteration?.(mkIter(1, 6.0));
    events().iteration?.(mkIter(2, 10.5));
    await until(() => q('.sparks', target) !== null, 'sparklines visible');
    expect(textOf(target)).toContain('2 / 3 iterations');
    expect(metricsSpy).toHaveBeenCalledTimes(1);

    // Non-terminal external poll advances phase without tearing down SSE or wiping sparklines
    setRun({
      ...runningRun,
      phase: 'evaluating',
      phase_detail: 'Evaluating across 2 envs',
      iteration: 2,
      mean_return: 10.5,
      best_return: 10.5,
    });
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).not.toHaveBeenCalled();
    expect(q('.sparks', target)).not.toBeNull();
    expect(textOf(q('.badge', target))).toBe('Evaluating');
    expect(textOf(q('.prog-head', target))).toContain('Evaluating across 2 envs');
    expect(metricsSpy).toHaveBeenCalledTimes(1);

    // Terminal external update (e.g. poll after missed SSE done) closes SSE, notifies parent refresh once, removes Stop, surfaces policy_id & scores
    setRun({
      ...runningRun,
      status: 'done',
      phase: 'done',
      phase_detail: null,
      iteration: 3,
      mean_return: 16.4,
      best_return: 16.4,
      env_scores: [{ env_id: 'builtin_arena_chase', env_name: 'Arena Chase', mean_return: 16.4, episodes: 4 }],
      policy_id: 'rlpol_ext_done',
    });
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(onRefresh).toHaveBeenCalledTimes(1);
    // Subsequent terminal snapshot must not trigger duplicate parent refreshes
    setRun({
      ...runningRun,
      status: 'done',
      phase: 'done',
      phase_detail: null,
      iteration: 3,
      mean_return: 16.4,
      best_return: 16.4,
      env_scores: [{ env_id: 'builtin_arena_chase', env_name: 'Arena Chase', mean_return: 16.4, episodes: 4 }],
      policy_id: 'rlpol_ext_done',
    });
    expect(onRefresh).toHaveBeenCalledTimes(1);
    expect(textOf(q('.badge', target))).toBe('Done');
    expect(textOf(q('.prog-head', target))).toContain('Done');
    expect(textOf(q('.prog-head', target))).not.toContain('Evaluating across 2 envs');
    expect(qa('button', target).some((b) => textOf(b) === 'Stop')).toBe(false);
    expect(textOf(target)).toContain('Continue RL');
    expect(textOf(target)).toContain('Download policy.folo');
    expect(textOf(target)).toContain('Arena Chase');
    expect(q('.sparks', target)).not.toBeNull();
  });

  it('ignores stale external props.run snapshots without clobbering live SSE progress or terminal state', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    const queuedRun: RlRun = {
      ...seed,
      id: 'rlrun_stale_guard',
      name: 'stale-guard-run',
      status: 'queued',
      phase: 'queued',
      phase_detail: 'Waiting in FIFO queue',
      transfer: null,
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
    vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: queuedRun.id, iterations: [], env_scores: [] });
    const { target, events, eventsSpy, closeSpy, setRun } = await monitor(api, queuedRun, 'subscribed');

    // Live SSE advances to running -> training_rl with 2 iterations
    events().status?.({ status: 'running', error: null });
    events().phase?.({
      phase: 'training_rl',
      detail: 'Iteration 2/3 · live',
      transfer: { source_task: 'omni', loaded_tensors: 52, total_tensors: 56 },
    });
    events().iteration?.(mkIter(1, 5.5));
    events().iteration?.(mkIter(2, 11.25));
    await until(() => q('.sparks', target) !== null, 'live sparklines visible');
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(textOf(target)).toContain('11.25');

    // Stale queued poll and stale earlier-iteration running poll must not regress live SSE state or reset SSE
    setRun({ ...queuedRun });
    setRun({
      ...queuedRun,
      status: 'running',
      phase: 'training_rl',
      phase_detail: 'Stale iteration 1',
      iteration: 1,
      mean_return: 5.5,
      best_return: 5.5,
    });
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).not.toHaveBeenCalled();
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(textOf(q('.prog-head', target))).toContain('Iteration 2/3 · live');
    expect(textOf(q('.prog-head', target))).not.toContain('Stale iteration 1');
    expect(textOf(target)).toContain('11.25');
    expect(q('.sparks', target)).not.toBeNull();

    // Live SSE finishes with policy_id; a late stale running poll must not reopen SSE or clobber terminal state
    events().done?.({ mean_return: 15.75, best_return: 15.75, policy_id: 'rlpol_live_final' });
    await until(() => textOf(q('.badge', target)) === 'Done', 'live done applied');
    expect(closeSpy).toHaveBeenCalledTimes(1);

    setRun({
      ...queuedRun,
      status: 'running',
      phase: 'training_rl',
      phase_detail: 'Stale running poll',
      iteration: 2,
      mean_return: 11.25,
      best_return: 11.25,
      policy_id: null,
    });
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(textOf(q('.badge', target))).toBe('Done');
    expect(qa('button', target).some((b) => textOf(b) === 'Stop')).toBe(false);
    expect(textOf(target)).toContain('Continue RL');
    expect(textOf(target)).toContain('15.75');
    expect(q('.sparks', target)).not.toBeNull();
  });

  it('reconciles LiveRunMonitor when stopping a run from RlRunsTab without a stopped SSE event and surfaces late failed/policy updates', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    let activeRun: RlRun = {
      ...seed,
      id: 'rlrun_runs_tab_stop',
      name: 'runs-tab-stop-target',
      status: 'running',
      phase: 'training_rl',
      phase_detail: 'Dyna round 2/2',
      iteration: 2,
      total_iterations: 5,
      mean_return: 8.4,
      best_return: 8.4,
      env_scores: [],
      policy_id: null,
      error: null,
      finished: null,
    };
    const closeSpy = vi.fn();
    let handlers: RlEventHandlers | null = null;
    const eventsSpy = vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => {
      handlers = h;
      return closeSpy;
    });
    vi.spyOn(api, 'rlRuns').mockImplementation(async () => [structuredClone(activeRun), structuredClone(seed)]);
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: activeRun.id, iterations: [], env_scores: [] });
    vi.spyOn(api, 'stopRlRun').mockImplementation(async (id) => {
      expect(id).toBe(activeRun.id);
      // Simulate server marking stopped without an SSE stopped frame arriving
      activeRun = { ...activeRun, status: 'stopped', phase: 'stopped', phase_detail: null };
      return structuredClone(activeRun);
    });

    const { target } = openRoute('/rl?tab=runs', () => <Rl />, { api, features: [RL_FEATURE] });
    const mon = await until(() => q('[data-rl-run-monitor="rlrun_runs_tab_stop"]', target), 'monitor mounted for active run');
    await until(() => handlers !== null, 'SSE subscribed');
    handlers!.iteration?.({ iteration: 1, total_iterations: 5, actor_loss: 0.3, critic_loss: 0.4, entropy: 0.9, mean_return: 4.2, elapsed_s: 1.0 });
    handlers!.iteration?.({ iteration: 2, total_iterations: 5, actor_loss: 0.2, critic_loss: 0.3, entropy: 0.85, mean_return: 8.4, elapsed_s: 2.0 });
    await until(() => q('.sparks', mon) !== null, 'sparklines mounted');
    expect(textOf(q('.badge', mon))).toBe('Training RL');
    expect(qa('button', mon).some((b) => textOf(b) === 'Stop')).toBe(true);
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(metricsSpy).toHaveBeenCalledTimes(1);

    // Click Stop in the RlRunsTab table row (outside LiveRunMonitor)
    click(q<HTMLButtonElement>('button[aria-label="Stop runs-tab-stop-target"]', target)!);
    await until(() => textOf(q('.badge', mon)) === 'Stopped', 'monitor reconciles to Stopped');
    expect(qa('button', mon).some((b) => textOf(b) === 'Stop')).toBe(false);
    expect(textOf(q('.prog-head', mon))).not.toContain('Dyna round 2/2');
    expect(q('.sparks', mon)).not.toBeNull();
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(eventsSpy).toHaveBeenCalledTimes(1);
    expect(metricsSpy).toHaveBeenCalledTimes(1);
    teardownRoute();

    // Also verify external failed transition, late policy_id attachment on done, and switching run IDs
    const failedBase: RlRun = { ...activeRun, id: 'rlrun_ext_fail', status: 'running', phase: 'training_rl', error: null };
    const api2 = new MockApi('normal', 0);
    vi.spyOn(api2, 'rlRunMetrics').mockResolvedValue({ run_id: failedBase.id, iterations: [], env_scores: [] });
    const m2 = await monitor(api2, failedBase, 'subscribed fail');
    m2.setRun({ ...failedBase, status: 'failed', phase: 'failed', phase_detail: 'Diverged', error: 'Gradient exploded' });
    expect(m2.closeSpy).toHaveBeenCalledTimes(1);
    expect(textOf(q('.badge', m2.target))).toBe('Failed');
    expect(textOf(m2.target)).toContain('Gradient exploded');
    expect(qa('button', m2.target).some((b) => textOf(b) === 'Stop')).toBe(false);

    // Switch props.run.id to a different run (done without policy_id), then attach policy_id externally
    const doneNoPolicy: RlRun = {
      ...seed,
      id: 'rlrun_done_late_policy',
      name: 'late-policy-run',
      status: 'done',
      phase: 'done',
      phase_detail: null,
      policy_id: null,
      error: null,
    };
    m2.setRun(doneNoPolicy);
    expect(textOf(q('.badge', m2.target))).toBe('Done');
    expect(textOf(m2.target)).not.toContain('Gradient exploded');
    expect(textOf(m2.target)).not.toContain('Continue RL');
    expect(m2.eventsSpy).toHaveBeenCalledTimes(1); // terminal run does not open SSE

    m2.setRun({ ...doneNoPolicy, policy_id: 'rlpol_attached_later' });
    expect(textOf(m2.target)).toContain('Continue RL');
    expect(textOf(m2.target)).toContain('Download policy.folo');

    // Conflicting terminal snapshot must not attach error onto a done run
    m2.setRun({ ...doneNoPolicy, status: 'failed', phase: 'failed', error: 'Conflicting error' });
    expect(textOf(q('.badge', m2.target))).toBe('Done');
    expect(textOf(m2.target)).not.toContain('Conflicting error');
  });

  it('guards SSE phase against regression and triggers reconcile on terminal phase events', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    const runningRun: RlRun = {
      ...seed,
      id: 'rlrun_phase_guard',
      name: 'phase-guard-run',
      status: 'running',
      phase: 'collecting_episodes',
      phase_detail: 'Collecting 4 episodes/env',
      iteration: 0,
      total_iterations: 2,
      mean_return: null,
      best_return: null,
      env_scores: [],
      policy_id: null,
      error: null,
      finished: null,
    };
    const finishedRun: RlRun = {
      ...runningRun,
      status: 'done',
      phase: 'done',
      phase_detail: null,
      iteration: 2,
      mean_return: 13.5,
      best_return: 13.5,
      policy_id: 'rlpol_phase_reconciled',
    };
    const runSpy = vi.spyOn(api, 'rlRun').mockResolvedValue(finishedRun);
    vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: runningRun.id, iterations: [], env_scores: [] });
    const { target, events, closeSpy, onRefresh } = await monitor(api, runningRun, 'subscribed');

    // In mock mode, mounting on collecting_episodes seeds adapting_dynamics as already seen, so both tier-1 and tier-2 regressions are ignored
    events().phase?.({ phase: 'preparing_base', detail: 'Stale prep' });
    events().phase?.({ phase: 'adapting_dynamics', detail: 'Stale adapt' });
    expect(textOf(q('.badge', target))).toBe('Collecting episodes');
    expect(textOf(q('.prog-head', target))).toContain('Collecting 4 episodes/env');

    // Advance forward to training_rl, then ignore out-of-order regression back to collecting_episodes
    events().phase?.({ phase: 'training_rl', detail: 'Training iter 1/2' });
    await until(() => textOf(q('.badge', target)) === 'Training RL', 'advanced to training_rl');
    events().phase?.({ phase: 'collecting_episodes', detail: 'Out-of-order collect' });
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(textOf(q('.prog-head', target))).toContain('Training iter 1/2');

    // Terminal SSE phase without a done/status event reconciles status, attaches policy_id, closes SSE, and refreshes once
    events().phase?.({ phase: 'done', detail: 'Finalizing' });
    await until(() => textOf(q('.badge', target)) === 'Done', 'reconciled to Done from terminal phase');
    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(onRefresh).toHaveBeenCalledTimes(1);
    expect(textOf(target)).toContain('Continue RL');
  });

  it('prevents cross-session stopRun races when switching runs mid-stop and formats stop toast accurately', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    const runA: RlRun = {
      ...seed, id: 'rlrun_stop_a', name: 'stop-race-a', status: 'running', phase: 'training_rl',
      phase_detail: 'Iter 1/4', iteration: 1, total_iterations: 4, policy_id: null, error: null, finished: null,
    };
    const runB: RlRun = {
      ...seed, id: 'rlrun_stop_b', name: 'stop-race-b', status: 'running', phase: 'training_rl',
      phase_detail: 'Iter 1/4', iteration: 1, total_iterations: 4, policy_id: null, error: null, finished: null,
    };
    const stopA = deferred<RlRun>();
    const stopB = deferred<RlRun>();
    vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: runA.id, iterations: [], env_scores: [] });
    vi.spyOn(api, 'stopRlRun')
      .mockReturnValueOnce(stopA.promise)
      .mockReturnValueOnce(stopB.promise);
    const { target, closeSpy, setRun } = await monitor(api, runA, 'subscribed run A');

    // Click Stop on Run A, then switch to Run B and click Stop on Run B while Run A's request is still in flight
    click(btn(target, 'Stop'));
    expect(btn(target, 'Stop').disabled).toBe(true);
    setRun(runB);
    expect(btn(target, 'Stop').disabled).toBe(false);
    click(btn(target, 'Stop'));
    expect(btn(target, 'Stop').disabled).toBe(true);

    // Resolving Run A's stop must not clobber Run B's running status or clear Run B's stopping spinner
    stopA.resolve({ ...runA, status: 'stopped', phase: 'stopped', phase_detail: null });
    await flushMicro();
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(btn(target, 'Stop').disabled).toBe(true);
    expect(toast.items.some((t) => String(t.title).includes('Stopped stop-race-a.'))).toBe(true);

    // Resolving Run B's stop reconciles Run B cleanly and closes its stream
    stopB.resolve({ ...runB, status: 'stopped', phase: 'stopped', phase_detail: null });
    await until(() => textOf(q('.badge', target)) === 'Stopped', 'run B reconciled to Stopped');
    expect(qa('button', target).some((b) => textOf(b) === 'Stop')).toBe(false);
    expect(closeSpy).toHaveBeenCalledTimes(2);
  });

  it('backfills missed terminal iteration metrics into KPIs after SSE done and handles A -> B -> A switching + post-close SSE frames', async () => {
    const api = new MockApi('normal', 0);
    const seed = (await api.rlRuns())[0]!;
    const runA: RlRun = {
      ...seed, id: 'rlrun_bf_a', name: 'backfill-a', status: 'running', phase: 'training_rl',
      phase_detail: 'Iter 0/2', iteration: 0, total_iterations: 2,
      mean_return: null, best_return: null, env_scores: [], policy_id: null, error: null, finished: null,
    };
    const runB: RlRun = {
      ...runA, id: 'rlrun_bf_b', name: 'backfill-b',
    };
    const iter1: RlRunIteration = { iteration: 1, total_iterations: 2, actor_loss: 0.4, critic_loss: 0.5, entropy: 0.9, mean_return: 7.2, elapsed_s: 1.0 };
    const iter2: RlRunIteration = { iteration: 2, total_iterations: 2, actor_loss: 0.111, critic_loss: 0.222, entropy: 0.777, mean_return: 14.2, elapsed_s: 2.0 };
    let metricsPayload: RlRunMetrics = { run_id: runA.id, iterations: [], env_scores: [] };
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(metricsPayload));
    const { target, events, eventsSpy, closeSpy, setRun } = await monitor(api, runA, 'subscribed A');

    // Stream iter 1 then SSE done (missing iter 2); external done snapshot triggers single backfill into KPIs + sparklines
    events().iteration?.(iter1);
    events().done?.({ mean_return: 14.2, best_return: 14.2, policy_id: 'rlpol_bf_a' });
    await until(() => textOf(q('.badge', target)) === 'Done', 'A done via SSE');
    expect(metricsSpy).toHaveBeenCalledTimes(1);

    metricsPayload = { run_id: runA.id, iterations: [iter1, iter2], env_scores: [] };
    setRun({ ...runA, status: 'done', phase: 'done', phase_detail: null, iteration: 2, mean_return: 14.2, best_return: 14.2, policy_id: 'rlpol_bf_a' });
    await until(() => q('.sparks', target) !== null && textOf(target).includes('0.111'), 'missed iter 2 backfilled into KPIs');
    expect(textOf(target)).toContain('0.222');
    expect(textOf(target)).toContain('0.777');
    expect(metricsSpy).toHaveBeenCalledTimes(2);

    // Repeat same-iteration terminal update must not trigger a duplicate metrics fetch
    setRun({ ...runA, status: 'done', phase: 'done', phase_detail: null, iteration: 2, mean_return: 14.2, best_return: 14.2, policy_id: 'rlpol_bf_a' });
    await flushMicro();
    expect(metricsSpy).toHaveBeenCalledTimes(2);

    // Switch A -> B -> A: stale A handlers are ignored on B, returning to A opens a fresh stream, and late frames after stop are dropped
    const staleHandlersA = events();
    setRun(runB);
    expect(eventsSpy).toHaveBeenCalledTimes(2);
    const handlersB = events();
    staleHandlersA.failed?.({ error: 'Stale A failure' });
    expect(textOf(q('.badge', target))).toBe('Training RL');
    expect(textOf(target)).not.toContain('Stale A failure');

    setRun(runA);
    expect(eventsSpy).toHaveBeenCalledTimes(3);
    expect(closeSpy).toHaveBeenCalledTimes(2); // A1 closed on done, B closed on switch back to A
    const freshHandlersA = events();
    handlersB.failed?.({ error: 'Stale B failure' });
    expect(textOf(target)).not.toContain('Stale B failure');

    setRun({ ...runA, status: 'stopped', phase: 'stopped', phase_detail: null });
    expect(closeSpy).toHaveBeenCalledTimes(3);
    expect(textOf(q('.badge', target))).toBe('Stopped');
    freshHandlersA.phase?.({ phase: 'evaluating', detail: 'Late phase' });
    freshHandlersA.iteration?.(iter2);
    freshHandlersA.done?.({ mean_return: 99, best_return: 99, policy_id: 'rlpol_late_drop' });
    freshHandlersA.failed?.({ error: 'Late failure' });
    expect(textOf(q('.badge', target))).toBe('Stopped');
    expect(textOf(target)).not.toContain('Late phase');
    expect(textOf(target)).not.toContain('Continue RL');
    expect(textOf(target)).not.toContain('Late failure');
  });
});
