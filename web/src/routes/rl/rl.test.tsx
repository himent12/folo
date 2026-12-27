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

function stubRunEvents(api: MockApi) {
  const closeSpy = vi.fn();
  let handlers: RlEventHandlers | null = null;
  const eventsSpy = vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => ((handlers = h), closeSpy));
  return { eventsSpy, closeSpy, events: () => handlers!, subscribed: () => handlers !== null };
}

async function monitor(api: MockApi, run: RlRun, ready: string) {
  const onRefresh = vi.fn();
  const runSig = signal(run);
  const stream = stubRunEvents(api);
  const { target } = openRoute('/rl', () => <LiveRunMonitor run={runSig.get()} onRefresh={onRefresh} />, { api, features: [RL_FEATURE] });
  await until(stream.subscribed, ready);
  const setRun = (next: RlRun) => { runSig.set(next); flush(); };
  return { target, ...stream, onRefresh, setRun };
}

const statusText = (root: ParentNode) => textOf(q('.badge', root));
const hasStopButton = (root: ParentNode) => qa('button', root).some((b) => textOf(b) === 'Stop');

// Polls must deliver fresh snapshots, even when a terminal result is repeated.
const stoppedRun = (run: RlRun): RlRun => ({ ...run, status: 'stopped', phase: 'stopped', phase_detail: null });
const completedRun = (run: RlRun, iteration: number, score: number, policy_id: string): RlRun => ({
  ...run, status: 'done', phase: 'done', phase_detail: null, iteration, mean_return: score, best_return: score, policy_id,
});
const arenaResult = (run: RlRun, score: number, policy: string): RlRun => ({
  ...completedRun(run, 3, score, policy),
  env_scores: [{ env_id: 'builtin_arena_chase', env_name: 'Arena Chase', mean_return: score, episodes: 4 }],
});

const stubEmptyMetrics = (api: MockApi, run: RlRun) =>
  vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: run.id, iterations: [], env_scores: [] });

const runFixture = (seed: RlRun, over: Partial<RlRun>): RlRun => ({
  ...seed, iteration: 0, total_iterations: 3, mean_return: null, best_return: null,
  env_scores: [], policy_id: null, error: null, finished: null, ...over,
});
const mkIter = (i: number, ret: number): RlRunIteration => ({
  iteration: i, total_iterations: 3, actor_loss: 0.25 / i, critic_loss: 0.35 / i, entropy: 0.9, mean_return: ret, elapsed_s: i * 1.1,
});

describe('FOLO Studio RL (#/rl)', () => {
  const envCheck = (root: ParentNode, id: string) => q<HTMLButtonElement>(`[data-rl-env-id="${id}"] [role="checkbox"]`, root);
  const autoSelectedToast = () => toast.items.some((t) => String(t.detail).includes('Selected automatically'));

  it.each(['keep', 'edit'] as const)('waits for the full selection after a gallery refresh failure (%s picks)', async (action) => {
    const api = new MockApi('normal', 0), generation = vi.spyOn(api, 'generateRlEnvs'), launch = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api, 'base models ready'), start = () => btn(target, 'Start RL training'), old = 'rlenv_seed_occl';
    click(await until(() => envCheck(target, old), 'existing environment'));
    vi.spyOn(api, 'rlEnvs').mockRejectedValueOnce(new Error('Gallery unavailable'));
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2'); click(btn(target, 'Generate 2 environments'));
    await until(() => q('[data-rl-suite-summary]', target), 'generation succeeded');
    expect([start().disabled, textOf(target).includes('1 of 3 selected environments loaded')]).toEqual([true, true]);
    await until(() => textOf(target).includes('Could not refresh RL environments'), 'gallery retry');
    expect([start().disabled, btn(target, /^Select all generated/).disabled, launch.mock.calls.length]).toEqual([true, true, 0]);

    const { envs } = await generation.mock.results[0]!.value, [first, second] = [envs[0]!.id, envs[1]!.id];
    if (action === 'edit') click(envCheck(target, old)!);
    click(btn(target, 'Retry'));
    await until(() => envCheck(target, first) && envCheck(target, second), 'generated environments loaded');
    expect(btn(target, /^Select all generated/).disabled).toBe(false);
    if (action === 'edit') click(envCheck(target, first)!);
    const expected = action === 'edit' ? [second] : [old, first, second];
    expect([textOf(target).includes(action === 'edit' ? '1 environment queued for training' : '3 environments queued for training'), start().disabled]).toEqual([true, false]);
    click(start()); expect(launch.mock.calls[0]![0].env_ids.toSorted()).toEqual(expected.toSorted());
  });

  it('keeps one tab stop, moves selection/focus in filtered base models, renders all families, and gates unsupported servers', async () => {
    const { target: tNo } = openRoute('/rl', () => <Rl />, { api: 'no-rl' });
    await until(() => textOf(tNo).includes('Reinforcement learning is not enabled on this server'), 'unsupported rl');
    expect(q('[role="tablist"]', tNo)).toBeNull();

    const target = await openRl('normal', 'base model cards');
    const cards = () => qa<HTMLButtonElement>('[data-base-model]', target);
    const stops = () => cards().filter((c) => c.tabIndex === 0).map((c) => c.dataset.baseModel);
    const selected = () => q<HTMLButtonElement>('[data-base-model][aria-checked="true"]', target);
    await until(selected, 'first model selected');
    expect(stops()).toEqual([selected()!.dataset.baseModel]);
    selected()!.focus(); fireKey(selected()!, 'ArrowRight');
    await until(() => selected() === cards()[1], 'next model selected');
    expect([document.activeElement === selected(), stops()]).toEqual([true, [selected()!.dataset.baseModel]]);

    const ids = cards().map((el) => el.dataset.baseModel ?? '');
    for (const prefix of ['detect:', 'world:', 'omni:', 'omni-rl:']) expect(ids.some((id) => id.startsWith(prefix)), prefix).toBe(true);
    click(btn(target, 'Vision')); expect([selected(), stops()]).toEqual([null, [cards()[0]!.dataset.baseModel]]);
    cards()[0]!.focus(); fireKey(cards()[0]!, 'ArrowUp');
    await until(() => selected() === cards().at(-1), 'wrap to last filtered model');
    expect([document.activeElement === selected(), stops(), selected()!.dataset.baseModel]).toEqual([true, [selected()!.dataset.baseModel], expect.stringMatching(/^detect:/)]);
    const detectCard = q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!;
    expect(textOf(detectCard)).toContain('Transfer weights and adapt dynamics');
    click(detectCard); await until(() => detectCard.getAttribute('aria-checked') === 'true', 'detect selected');
    expect(textOf(target)).toContain('Auto weight-transfer + dynamics adaptation → RL');
  });

  it('pre-selects ?base=detect:<id> and surfaces RL this model links on Model and World screens', async () => {
    const api = new MockApi('normal', 0), targetDetect = (await api.models())[0]!;
    const { target } = openRoute(`/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}`, () => <Rl />, { api, features: [RL_FEATURE] });
    const card = await until(() => q<HTMLButtonElement>(`[data-base-model="detect:${targetDetect.id}"]`, target), 'pre-selected detect card');
    await until(() => card.getAttribute('aria-checked') === 'true', 'pre-selected aria-checked');
    expect(textOf(target)).toContain(`Selected: ${targetDetect.name}`);

    const { target: tModel } = openRoute(`/models/${targetDetect.id}`, () => <Model />, { api, features: [RL_FEATURE] });
    const modelRlLink = await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}"]`, tModel), 'model rl button');
    const modelCompareLink = q<HTMLAnchorElement>(`a[href="#/models/compare?ids=${encodeURIComponent(targetDetect.id)}"]`, tModel);
    expect([textOf(modelRlLink), modelCompareLink !== null, textOf(modelCompareLink)]).toEqual([expect.stringContaining('RL this model'), true, expect.stringContaining('Compare')]);

    const worldModels = (await api.worldModels()).filter((m) => m.imgsz > 0);
    const { target: tWorld } = openRoute('/world?tab=models', () => <World />, { api, features: ['world_models', RL_FEATURE] });
    expect(await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`world:${worldModels[0]!.id}`)}"]`, tWorld), 'world rl link')).not.toBeNull();
  });

  it('generates tailored RL environments, previews/re-seeds them, launches multi-env RL, and creates a reusable policy', async () => {
    const api = new MockApi('normal', 0), genSpy = vi.spyOn(api, 'generateRlEnvs'), createRunSpy = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api, 'base models loaded');
    await until(() => qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target).length === 3, 'all 3 agents loaded');
    const agentRadios = qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target);
    expect(agentRadios.map(textOf)).toEqual(['Claude Code', 'Codex', 'Antigravity']);
    for (const name of ['Antigravity', 'Codex']) { const r = agentRadios.find((x) => textOf(x) === name)!; click(r); expect(r.getAttribute('aria-checked'), name).toBe('true'); }

    typeIn(q<HTMLTextAreaElement>('#rl-env-goal', target)!, 'Master fast evasion with moving decoys');
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '3');
    const beforeCount = qa('[data-rl-env-id]', target).length;
    click(btn(target, 'Generate 3 environments'));
    await until(() => genSpy.mock.calls.length === 1, 'generateRlEnvs called');
    expect(genSpy.mock.calls[0]![0]).toMatchObject({ agent: 'codex', goal: 'Master fast evasion with moving decoys', count: 3, difficulty_spread: 'curriculum' });
    await until(() => qa('[data-rl-env-id]', target).length === beforeCount + 3 && q('[data-rl-suite-summary]', target) !== null, '3 new envs and rationale');
    expect(textOf(q('[data-rl-suite-summary]', target))).toContain('Codex synthesized a 3-environment curriculum suite');
    const selectedCards = qa('[data-rl-env-id].selected', target), firstCard = selectedCards[0]!, src0 = q<HTMLImageElement>('img', firstCard)!.src;
    expect([selectedCards.length, src0.includes('data:image/svg+xml')]).toEqual([3, true]);
    click(btn(firstCard, 'Re-seed')); await until(() => q<HTMLImageElement>('img', firstCard)!.src !== src0, 'preview re-seeded');
    teardownRoute();

    const target2 = await openRl(api, 'base models ready');
    const createRunSpy2 = vi.spyOn(api, 'createRlRun');
    await until(() => qa('[data-rl-env-id]', target2).length >= 3, 'envs ready');
    click(q<HTMLButtonElement>('[data-base-model^="detect:"]', target2)!);
    await until(() => q('#rl-adapt', target2) !== null, 'adapt epochs input visible for detect base');
    typeIn(q<HTMLInputElement>('#rl-env-count', target2)!, '2'); click(btn(target2, 'Generate 2 environments'));
    await until(() => qa('[data-rl-env-id].selected', target2).length === 2, '2 generated envs selected');
    const dynaInput = q<HTMLInputElement>('#rl-dyna', target2)!;
    expect([dynaInput.min, dynaInput.max]).toEqual(['1', '100']);
    typeIn(dynaInput, '0'); typeIn(q<HTMLInputElement>('#rl-iters', target2)!, '3');
    click(btn(target2, 'Start RL training'));
    await until(() => createRunSpy2.mock.calls.length === 1, 'createRlRun called');
    expect([createRunSpy2.mock.calls[0]![0].env_ids.length, createRunSpy2.mock.calls[0]![0].dyna_rounds]).toEqual([2, 2]);
    const mon = () => q('[data-rl-run-monitor]', target2);
    await until(() => mon() && textOf(mon()).includes('Transferred') && textOf(mon()).includes('Continue RL'), 'transfer badge and finished policy');
    expect(textOf(mon())).toContain('Per-environment evaluation return');
    click(btn(target2, /^Policies/)); await until(() => q('[data-rl-tab="policies"]', target2) !== null, 'policies tab shown');
    const policies = await api.rlPolicies();
    expect([policies.length >= 2, textOf(target2).includes(policies[0]!.name)]).toEqual([true, true]);
  });

  it.each(['change base', 'edit selection', 'leave and return'] as const)(
    'keeps late environments in the gallery without changing the training selection (%s)',
    async (action) => {
      const api = new MockApi('normal', 0), held = deferred(), generate = api.generateRlEnvs.bind(api);
      const submitted = vi.spyOn(api, 'generateRlEnvs').mockImplementation(async (req) => { await held.promise; return generate(req); });
      const launch = vi.spyOn(api, 'createRlRun'), target = await openRl(api, 'base models ready');
      const cards = () => qa('[data-rl-env-id]', target), pick = await until(() => envCheck(target, 'rlenv_seed_occl'), 'environment ready');
      const initialCount = cards().length;
      if (action !== 'edit selection') click(pick);
      typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2'); click(btn(target, 'Generate 2 environments'));
      expect(submitted).toHaveBeenCalledOnce();
      if (action === 'change base') click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', target)!);
      else if (action === 'edit selection') click(pick);
      else {
        click(btn(target, /^Policies/)); await until(() => q('[data-rl-tab="policies"]', target), 'policies');
        click(btn(target, 'Studio')); await until(() => q('[data-rl-tab="studio"]', target), 'back in Studio');
      }
      held.resolve(); await until(() => cards().length === initialCount + 2, 'saved environments appear');
      expect([qa('[data-rl-env-id].selected', target).map((el) => el.getAttribute('data-rl-env-id')), autoSelectedToast()]).toEqual([['rlenv_seed_occl'], false]);
      if (action !== 'edit selection') expect(q('[data-rl-suite-summary]', target)).toBeNull();
      click(btn(target, 'Start RL training')); expect(launch.mock.calls[0]![0].env_ids).toEqual(['rlenv_seed_occl']);
    },
  );

  it('guards launch selection across concurrent checkpoint registration and ignores late generation errors', async () => {
    const api = new MockApi('normal', 0), register = api.registerRlBaseModel.bind(api), generate = api.generateRlEnvs.bind(api);
    const checkpoint = deferred<RlBaseModel>(), batch = deferred<GenerateRlEnvsResponse>();
    const registration = vi.spyOn(api, 'registerRlBaseModel').mockReturnValueOnce(checkpoint.promise);
    const generation = vi.spyOn(api, 'generateRlEnvs').mockReturnValueOnce(batch.promise);
    const launch = vi.spyOn(api, 'createRlRun'), target = await openRl(api, 'base models ready');
    click(await until(() => envCheck(target, 'builtin_arena_chase'), 'arena ready'));
    click(btn(target, 'Generate 4 environments')); click(btn(target, 'Register .folo checkpoint'));
    typeIn(q<HTMLInputElement>('#rl-reg-path', target)!, 'replacement.folo'); click(btn(target, 'Register checkpoint'));
    const [suite, model] = [await generate(generation.mock.calls[0]![0]), await register(registration.mock.calls[0]![0])];
    // Queue both continuations before registration can schedule the form's cleanup.
    checkpoint.resolve(model); batch.resolve(suite);
    await until(() => q(`[data-base-model="${model.id}"][aria-checked="true"]`, target) && q(`[data-rl-env-id="${suite.envs[0]!.id}"]`, target), 'registered checkpoint and old batch');
    click(btn(target, 'Start RL training'));
    expect(launch.mock.calls[0]![0]).toMatchObject({ base_model_id: model.id, env_ids: ['builtin_arena_chase'] });
    expect(autoSelectedToast()).toBe(false);
    teardownRoute();

    const api2 = new MockApi('normal', 0), first = deferred(), second = deferred(), gen2 = api2.generateRlEnvs.bind(api2);
    const spy = vi.spyOn(api2, 'generateRlEnvs')
      .mockImplementationOnce(async () => { await first.promise; throw new Error('Old suite failed'); })
      .mockImplementationOnce(async (req) => { await second.promise; return gen2(req); });
    const t2 = await openRl(api2, 'base models ready'), submit = () => btn(t2, 'Generate 4 environments');
    click(submit()); click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', t2)!); click(submit());
    expect(spy).toHaveBeenCalledTimes(2);
    first.resolve(); await flushMicro(); expect([textOf(t2).includes('Old suite failed'), submit().disabled]).toEqual([false, true]);
    second.resolve(); await until(() => qa('[data-rl-env-id].selected', t2).length === 4, 'new batch selected');
    expect(submit().disabled).toBe(false);
  });

  it('handles queued -> running -> completed SSE status events, reconnect deduplication, and clears stale phaseDetail on done/stopped', async () => {
    const api = new MockApi('normal', 0), seed = (await api.rlRuns())[0]!;
    const queuedRun = runFixture(seed, { id: 'rlrun_queued_sse', name: 'queued-sse-run', status: 'queued', phase: 'queued', phase_detail: 'Waiting in FIFO queue' });
    let currentRun: RlRun = queuedRun, currentMetrics: RlRunMetrics = { run_id: queuedRun.id, iterations: [], env_scores: [] };
    const rlRunSpy = vi.spyOn(api, 'rlRun').mockImplementation(async () => structuredClone(currentRun));
    const rlMetricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(currentMetrics));
    const { target, events, closeSpy, onRefresh } = await monitor(api, queuedRun, 'subscribed to rlRunEvents');
    expect([statusText(target), rlMetricsSpy.mock.calls.length]).toEqual(['Queued', 1]);
    events().status?.({ status: 'running', error: null }); await until(() => statusText(target) === 'Running', 'Queued -> Running');
    events().iteration?.(mkIter(1, 5.5)); await until(() => textOf(target).includes('1 / 3 iterations'), 'live iter 1');
    currentRun = { ...queuedRun, status: 'running', phase: 'training_rl', iteration: 2, mean_return: 9.25, best_return: 9.25 };
    currentMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25)], env_scores: [] };
    events().reconnect?.(); await until(() => textOf(target).includes('2 / 3 iterations'), 'reconnect deduplicates');
    expect([statusText(target), rlRunSpy.mock.calls.length, rlMetricsSpy.mock.calls.length, closeSpy.mock.calls.length]).toEqual(['Training RL', 1, 2, 0]);
    currentRun = arenaResult(queuedRun, 14.8, 'rlpol_finished_sse');
    currentMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25), mkIter(3, 14.8)], env_scores: currentRun.env_scores };
    events().status?.({ status: 'completed', error: null });
    expect([closeSpy.mock.calls.length, onRefresh.mock.calls.length]).toEqual([1, 1]);
    await until(() => textOf(target).includes('Continue RL'), 'reconciles policy_id');
    expect([statusText(target), textOf(target).includes('3 / 3 iterations'), textOf(target).includes('Arena Chase'), rlRunSpy.mock.calls.length, rlMetricsSpy.mock.calls.length]).toEqual(['Done', true, true, 2, 3]);
    teardownRoute();

    const runningRun = runFixture(seed, { id: 'rlrun_terminal_detail', name: 'terminal-detail-run', status: 'running', phase: 'training_rl', phase_detail: 'Dyna round 2/2', iteration: 2, total_iterations: 4 });
    for (const kind of ['done', 'stopped'] as const) {
      const m = await monitor(api, runningRun, `subscribed (${kind})`), heading = () => textOf(q('.prog-head', m.target));
      expect(heading()).toContain('Dyna round 2/2');
      if (kind === 'done') m.events().done?.({ mean_return: 11.2, best_return: 11.2, policy_id: 'rlpol_done_clear' }); else m.events().stopped?.({});
      await until(() => heading().includes(kind === 'done' ? 'Done' : 'Stopped'), `${kind} clears phaseDetail`);
      expect(heading(), kind).not.toContain('Dyna round 2/2');
      teardownRoute();
    }
  });

  it('selects RL runs with Enter or Space on the row without triggering from nested action buttons', async () => {
    const api = new MockApi('normal', 0);
    const created = await api.createRlRun({ name: 'second-keyboard-run', base_model_id: 'omni:omni_arena_n', env_ids: ['builtin_arena_chase'], iterations: 500 });
    const { target } = openRoute('/rl?tab=runs', () => <Rl />, { api, features: [RL_FEATURE] });
    await until(() => qa('[data-rl-tab="runs"] tbody tr', target).length === 2, 'two rl runs loaded');
    const rows = () => qa<HTMLTableRowElement>('[data-rl-tab="runs"] tbody tr', target);
    const monitorId = () => q('[data-rl-run-monitor]', target)?.getAttribute('data-rl-run-monitor');
    expect([monitorId(), rows()[0]!.getAttribute('aria-selected')]).toEqual([created.id, 'true']);

    rows()[1]!.focus(); fireKey(rows()[1]!, 'Enter');
    await until(() => monitorId() === 'rlrun_seed_1', 'Enter selects second run');
    expect(rows()[1]!.getAttribute('aria-selected')).toBe('true');

    rows()[0]!.focus();
    expect([fireKey(rows()[0]!, 'Enter', { ctrlKey: true }).defaultPrevented, monitorId()]).toEqual([false, 'rlrun_seed_1']);

    rows()[0]!.focus();
    expect(fireKey(rows()[0]!, ' ').defaultPrevented).toBe(true);
    await until(() => monitorId() === created.id, 'Space selects first run');
    expect(rows()[0]!.getAttribute('aria-selected')).toBe('true');

    rows()[1]!.focus(); fireKey(rows()[1]!, 'Enter');
    await until(() => monitorId() === 'rlrun_seed_1', 'switched back to seed run');
    const stopBtn = btn(rows()[0]!, 'Stop'); stopBtn.focus();
    expect([fireKey(stopBtn, 'Enter').defaultPrevented, fireKey(stopBtn, ' ').defaultPrevented]).toEqual([false, false]);
    await flushMicro();
    expect([
      monitorId(),
      qa('[data-rl-tab="runs"] thead th.hide-sm', target).some((th) => textOf(th) === 'Status'),
      rows()[0]!.children[1]!.classList.contains('hide-sm'),
      q('.phone-status', rows()[0]!) !== null,
    ]).toEqual(['rlrun_seed_1', true, true, true]);
  });

  it('reconciles external props.run updates without resetting SSE/iterations and closes SSE on terminal transitions', async () => {
    const api = new MockApi('normal', 0);
    const runningRun = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_ext_reconcile', name: 'ext-reconcile-run', status: 'running', phase: 'training_rl', phase_detail: 'Dyna round 1/2' });
    const metricsSpy = stubEmptyMetrics(api, runningRun);
    const { target, events, eventsSpy, closeSpy, onRefresh, setRun } = await monitor(api, runningRun, 'subscribed');

    events().iteration?.(mkIter(1, 6.0)); events().iteration?.(mkIter(2, 10.5));
    await until(() => q('.sparks', target) !== null, 'sparklines visible');
    expect([textOf(target).includes('2 / 3 iterations'), metricsSpy.mock.calls.length]).toEqual([true, 1]);

    // Non-terminal external poll advances phase without tearing down SSE or wiping sparklines
    setRun({ ...runningRun, phase: 'evaluating', phase_detail: 'Evaluating across 2 envs', iteration: 2, mean_return: 10.5, best_return: 10.5 });
    expect([eventsSpy.mock.calls.length, closeSpy.mock.calls.length, q('.sparks', target) !== null, statusText(target), textOf(q('.prog-head', target)).includes('Evaluating across 2 envs'), metricsSpy.mock.calls.length])
      .toEqual([1, 0, true, 'Evaluating', true, 1]);

    // Terminal external update closes SSE, notifies parent refresh once, removes Stop, surfaces policy_id & scores
    setRun(arenaResult(runningRun, 16.4, 'rlpol_ext_done'));
    setRun(arenaResult(runningRun, 16.4, 'rlpol_ext_done'));
    const body = textOf(target), prog = textOf(q('.prog-head', target));
    expect([
      closeSpy.mock.calls.length, eventsSpy.mock.calls.length, onRefresh.mock.calls.length, statusText(target),
      prog.includes('Done'), prog.includes('Evaluating across 2 envs'), hasStopButton(target),
      body.includes('Continue RL'), body.includes('Download policy.folo'), body.includes('Arena Chase'), q('.sparks', target) !== null,
    ]).toEqual([1, 1, 1, 'Done', true, false, false, true, true, true, true]);
  });

  it('ignores stale external props.run snapshots without clobbering live SSE progress or terminal state', async () => {
    const api = new MockApi('normal', 0);
    const queuedRun = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_stale_guard', name: 'stale-guard-run', status: 'queued', phase: 'queued', phase_detail: 'Waiting in FIFO queue', transfer: null });
    stubEmptyMetrics(api, queuedRun);
    const { target, events, eventsSpy, closeSpy, setRun } = await monitor(api, queuedRun, 'subscribed');

    events().status?.({ status: 'running', error: null });
    events().phase?.({ phase: 'training_rl', detail: 'Iteration 2/3 · live', transfer: { source_task: 'omni', loaded_tensors: 52, total_tensors: 56 } });
    events().iteration?.(mkIter(1, 5.5)); events().iteration?.(mkIter(2, 11.25));
    await until(() => q('.sparks', target) !== null, 'live sparklines visible');
    expect([statusText(target), textOf(target).includes('11.25')]).toEqual(['Training RL', true]);

    const stalePoll = (phase_detail: string, iteration: number, score: number): RlRun => ({ ...queuedRun, status: 'running', phase: 'training_rl', phase_detail, iteration, mean_return: score, best_return: score });
    setRun({ ...queuedRun }); setRun(stalePoll('Stale iteration 1', 1, 5.5));
    expect([
      eventsSpy.mock.calls.length, closeSpy.mock.calls.length, statusText(target),
      textOf(q('.prog-head', target)).includes('Iteration 2/3 · live'), textOf(q('.prog-head', target)).includes('Stale iteration 1'),
      textOf(target).includes('11.25'), q('.sparks', target) !== null,
    ]).toEqual([1, 0, 'Training RL', true, false, true, true]);

    events().done?.({ mean_return: 15.75, best_return: 15.75, policy_id: 'rlpol_live_final' });
    await until(() => statusText(target) === 'Done', 'live done applied');
    setRun(stalePoll('Stale running poll', 2, 11.25));
    expect([eventsSpy.mock.calls.length, closeSpy.mock.calls.length, statusText(target), hasStopButton(target), textOf(target).includes('Continue RL'), textOf(target).includes('15.75'), q('.sparks', target) !== null])
      .toEqual([1, 1, 'Done', false, true, true, true]);
  });

  it('reconciles LiveRunMonitor when stopping a run from RlRunsTab without a stopped SSE event and surfaces late failed/policy updates', async () => {
    const api = new MockApi('normal', 0), seed = (await api.rlRuns())[0]!;
    let activeRun = runFixture(seed, { id: 'rlrun_runs_tab_stop', name: 'runs-tab-stop-target', status: 'running', phase: 'training_rl', phase_detail: 'Dyna round 2/2', iteration: 2, total_iterations: 5, mean_return: 8.4, best_return: 8.4 });
    const { closeSpy, events, eventsSpy, subscribed } = stubRunEvents(api);
    vi.spyOn(api, 'rlRuns').mockImplementation(async () => [structuredClone(activeRun), structuredClone(seed)]);
    const metricsSpy = stubEmptyMetrics(api, activeRun);
    vi.spyOn(api, 'stopRlRun').mockImplementation(async (id) => { expect(id).toBe(activeRun.id); activeRun = stoppedRun(activeRun); return structuredClone(activeRun); });

    const { target } = openRoute('/rl?tab=runs', () => <Rl />, { api, features: [RL_FEATURE] });
    const mon = await until(() => q('[data-rl-run-monitor="rlrun_runs_tab_stop"]', target), 'monitor mounted for active run');
    await until(subscribed, 'SSE subscribed');
    events().iteration?.({ ...mkIter(1, 4.2), total_iterations: 5 }); events().iteration?.({ ...mkIter(2, 8.4), total_iterations: 5 });
    await until(() => q('.sparks', mon) !== null, 'sparklines mounted');
    expect([statusText(mon), hasStopButton(mon), eventsSpy.mock.calls.length, metricsSpy.mock.calls.length]).toEqual(['Training RL', true, 1, 1]);

    click(q<HTMLButtonElement>('button[aria-label="Stop runs-tab-stop-target"]', target)!);
    await until(() => statusText(mon) === 'Stopped', 'monitor reconciles to Stopped');
    expect([hasStopButton(mon), textOf(q('.prog-head', mon)).includes('Dyna round 2/2'), q('.sparks', mon) !== null, closeSpy.mock.calls.length, eventsSpy.mock.calls.length, metricsSpy.mock.calls.length])
      .toEqual([false, false, true, 1, 1, 1]);
    teardownRoute();

    const failedBase: RlRun = { ...activeRun, id: 'rlrun_ext_fail', status: 'running', phase: 'training_rl', error: null };
    const api2 = new MockApi('normal', 0); stubEmptyMetrics(api2, failedBase);
    const m2 = await monitor(api2, failedBase, 'subscribed fail');
    m2.setRun({ ...failedBase, status: 'failed', phase: 'failed', phase_detail: 'Diverged', error: 'Gradient exploded' });
    expect([m2.closeSpy.mock.calls.length, statusText(m2.target), textOf(m2.target).includes('Gradient exploded'), hasStopButton(m2.target)]).toEqual([1, 'Failed', true, false]);

    const doneNoPolicy: RlRun = { ...seed, id: 'rlrun_done_late_policy', name: 'late-policy-run', status: 'done', phase: 'done', phase_detail: null, policy_id: null, error: null };
    m2.setRun(doneNoPolicy);
    expect([statusText(m2.target), textOf(m2.target).includes('Gradient exploded'), textOf(m2.target).includes('Continue RL'), m2.eventsSpy.mock.calls.length]).toEqual(['Done', false, false, 1]);
    m2.setRun({ ...doneNoPolicy, policy_id: 'rlpol_attached_later' });
    expect([textOf(m2.target).includes('Continue RL'), textOf(m2.target).includes('Download policy.folo')]).toEqual([true, true]);
    m2.setRun({ ...doneNoPolicy, status: 'failed', phase: 'failed', error: 'Conflicting error' });
    expect([statusText(m2.target), textOf(m2.target).includes('Conflicting error')]).toEqual(['Done', false]);
  });

  it('guards SSE phase against regression and triggers reconcile on terminal phase events', async () => {
    const api = new MockApi('normal', 0);
    const runningRun = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_phase_guard', name: 'phase-guard-run', status: 'running', phase: 'collecting_episodes', phase_detail: 'Collecting 4 episodes/env', total_iterations: 2 });
    const runSpy = vi.spyOn(api, 'rlRun').mockResolvedValue(completedRun(runningRun, 2, 13.5, 'rlpol_phase_reconciled'));
    stubEmptyMetrics(api, runningRun);
    const { target, events, closeSpy, onRefresh } = await monitor(api, runningRun, 'subscribed');

    events().phase?.({ phase: 'preparing_base', detail: 'Stale prep' });
    events().phase?.({ phase: 'adapting_dynamics', detail: 'Stale adapt' });
    expect([statusText(target), textOf(q('.prog-head', target)).includes('Collecting 4 episodes/env')]).toEqual(['Collecting episodes', true]);

    events().phase?.({ phase: 'training_rl', detail: 'Training iter 1/2' });
    await until(() => statusText(target) === 'Training RL', 'advanced to training_rl');
    events().phase?.({ phase: 'collecting_episodes', detail: 'Out-of-order collect' });
    expect([statusText(target), textOf(q('.prog-head', target)).includes('Training iter 1/2')]).toEqual(['Training RL', true]);

    events().phase?.({ phase: 'done', detail: 'Finalizing' });
    await until(() => statusText(target) === 'Done', 'reconciled to Done from terminal phase');
    expect([runSpy.mock.calls.length, closeSpy.mock.calls.length, onRefresh.mock.calls.length, textOf(target).includes('Continue RL')]).toEqual([1, 1, 1, true]);
  });

  it('prevents cross-session stopRun races when switching runs mid-stop and formats stop toast accurately', async () => {
    const api = new MockApi('normal', 0);
    const runA = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_stop_a', name: 'stop-race-a', status: 'running', phase: 'training_rl', phase_detail: 'Iter 1/4', iteration: 1, total_iterations: 4 });
    const runB: RlRun = { ...runA, id: 'rlrun_stop_b', name: 'stop-race-b' };
    const stopA = deferred<RlRun>(), stopB = deferred<RlRun>();
    stubEmptyMetrics(api, runA);
    vi.spyOn(api, 'stopRlRun').mockReturnValueOnce(stopA.promise).mockReturnValueOnce(stopB.promise);
    const { target, closeSpy, setRun } = await monitor(api, runA, 'subscribed run A');

    click(btn(target, 'Stop')); expect(btn(target, 'Stop').disabled).toBe(true);
    setRun(runB); expect(btn(target, 'Stop').disabled).toBe(false);
    click(btn(target, 'Stop')); expect(btn(target, 'Stop').disabled).toBe(true);

    stopA.resolve(stoppedRun(runA)); await flushMicro();
    expect([statusText(target), btn(target, 'Stop').disabled, toast.items.some((t) => String(t.title).includes('Stopped stop-race-a.'))]).toEqual(['Training RL', true, true]);

    stopB.resolve(stoppedRun(runB));
    await until(() => statusText(target) === 'Stopped', 'run B reconciled to Stopped');
    expect([hasStopButton(target), closeSpy.mock.calls.length]).toEqual([false, 2]);
  });

  it('backfills missed terminal iteration metrics into KPIs after SSE done and handles A -> B -> A switching + post-close SSE frames', async () => {
    const api = new MockApi('normal', 0);
    const runA = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_bf_a', name: 'backfill-a', status: 'running', phase: 'training_rl', phase_detail: 'Iter 0/2', total_iterations: 2 });
    const runB: RlRun = { ...runA, id: 'rlrun_bf_b', name: 'backfill-b' };
    const iter1: RlRunIteration = { iteration: 1, total_iterations: 2, actor_loss: 0.4, critic_loss: 0.5, entropy: 0.9, mean_return: 7.2, elapsed_s: 1.0 };
    const iter2: RlRunIteration = { iteration: 2, total_iterations: 2, actor_loss: 0.111, critic_loss: 0.222, entropy: 0.777, mean_return: 14.2, elapsed_s: 2.0 };
    let metricsPayload: RlRunMetrics = { run_id: runA.id, iterations: [], env_scores: [] };
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(metricsPayload));
    const { target, events, eventsSpy, closeSpy, setRun } = await monitor(api, runA, 'subscribed A');

    events().iteration?.(iter1); events().done?.({ mean_return: 14.2, best_return: 14.2, policy_id: 'rlpol_bf_a' });
    await until(() => statusText(target) === 'Done', 'A done via SSE');
    expect(metricsSpy).toHaveBeenCalledTimes(1);

    metricsPayload = { run_id: runA.id, iterations: [iter1, iter2], env_scores: [] };
    setRun(completedRun(runA, 2, 14.2, 'rlpol_bf_a'));
    await until(() => q('.sparks', target) !== null && textOf(target).includes('0.111'), 'missed iter 2 backfilled into KPIs');
    setRun(completedRun(runA, 2, 14.2, 'rlpol_bf_a')); await flushMicro();
    expect([textOf(target).includes('0.222'), textOf(target).includes('0.777'), metricsSpy.mock.calls.length]).toEqual([true, true, 2]);

    const staleHandlersA = events();
    setRun(runB); const handlersB = events();
    staleHandlersA.failed?.({ error: 'Stale A failure' });
    expect([eventsSpy.mock.calls.length, statusText(target), textOf(target).includes('Stale A failure')]).toEqual([2, 'Training RL', false]);

    setRun(runA); const freshHandlersA = events();
    handlersB.failed?.({ error: 'Stale B failure' });
    expect([eventsSpy.mock.calls.length, closeSpy.mock.calls.length, textOf(target).includes('Stale B failure')]).toEqual([3, 2, false]);

    setRun(stoppedRun(runA));
    freshHandlersA.phase?.({ phase: 'evaluating', detail: 'Late phase' });
    freshHandlersA.iteration?.(iter2);
    freshHandlersA.done?.({ mean_return: 99, best_return: 99, policy_id: 'rlpol_late_drop' });
    freshHandlersA.failed?.({ error: 'Late failure' });
    const body = textOf(target);
    expect([closeSpy.mock.calls.length, statusText(target), body.includes('Late phase'), body.includes('Continue RL'), body.includes('Late failure')]).toEqual([3, 'Stopped', false, false, false]);
  });
});
