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

async function openRl(api: MockApi | 'normal', ready = 'base models ready') {
  const { target } = openRoute('/rl', () => <Rl />, { api, features: [RL_FEATURE] });
  await until(() => qa('[data-base-model]', target).length >= 3, ready);
  return target;
}
function stubRunEvents(api: MockApi) {
  const closeSpy = vi.fn(); let handlers: RlEventHandlers | null = null;
  const eventsSpy = vi.spyOn(api, 'rlRunEvents').mockImplementation((_id, h) => ((handlers = h), closeSpy));
  return { eventsSpy, closeSpy, events: () => handlers!, subscribed: () => handlers !== null };
}
async function monitor(api: MockApi, run: RlRun, ready = 'subscribed') {
  const onRefresh = vi.fn(), runSig = signal(run), stream = stubRunEvents(api);
  const { target } = openRoute('/rl', () => <LiveRunMonitor run={runSig.get()} onRefresh={onRefresh} />, { api, features: [RL_FEATURE] });
  await until(stream.subscribed, ready);
  return { target, ...stream, onRefresh, setRun: (next: RlRun) => (runSig.set(next), flush()) };
}
const statusText = (r: ParentNode) => textOf(q('.badge', r));
const hasStop = (r: ParentNode) => qa('button', r).some((b) => textOf(b) === 'Stop');
const stoppedRun = (r: RlRun): RlRun => ({ ...r, status: 'stopped', phase: 'stopped', phase_detail: null });
const doneRun = (r: RlRun, iteration: number, score: number, policy_id: string): RlRun =>
  ({ ...r, status: 'done', phase: 'done', phase_detail: null, iteration, mean_return: score, best_return: score, policy_id });
const arenaResult = (r: RlRun, score: number, policy: string): RlRun =>
  ({ ...doneRun(r, 3, score, policy), env_scores: [{ env_id: 'builtin_arena_chase', env_name: 'Arena Chase', mean_return: score, episodes: 4 }] });
const emptyMetrics = (api: MockApi, r: RlRun) => vi.spyOn(api, 'rlRunMetrics').mockResolvedValue({ run_id: r.id, iterations: [], env_scores: [] });
const runFixture = (seed: RlRun, over: Partial<RlRun>): RlRun =>
  ({ ...seed, iteration: 0, total_iterations: 3, mean_return: null, best_return: null, env_scores: [], policy_id: null, error: null, finished: null, ...over });
const mkIter = (i: number, ret: number, total_iterations = 3): RlRunIteration =>
  ({ iteration: i, total_iterations, actor_loss: 0.25 / i, critic_loss: 0.35 / i, entropy: 0.9, mean_return: ret, elapsed_s: i * 1.1 });

describe('FOLO Studio RL (#/rl)', () => {
  const envCheck = (root: ParentNode, id: string) => q<HTMLButtonElement>(`[data-rl-env-id="${id}"] [role="checkbox"]`, root);
  const autoToast = () => toast.items.some((t) => String(t.detail).includes('Selected automatically'));

  it.each(['keep', 'edit'] as const)('waits for the full selection after a gallery refresh failure (%s picks)', async (action) => {
    const api = new MockApi('normal', 0), generation = vi.spyOn(api, 'generateRlEnvs'), launch = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api), start = () => btn(target, 'Start RL training'), old = 'rlenv_seed_occl';
    click(await until(() => envCheck(target, old), 'existing env'));
    vi.spyOn(api, 'rlEnvs').mockRejectedValueOnce(new Error('Gallery unavailable'));
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2'); click(btn(target, 'Generate 2 environments'));
    await until(() => q('[data-rl-suite-summary]', target), 'generated');
    expect([start().disabled, textOf(target).includes('1 of 3 selected environments loaded')]).toEqual([true, true]);
    await until(() => textOf(target).includes('Could not refresh RL environments'), 'gallery retry');
    expect([start().disabled, btn(target, /^Select all generated/).disabled, launch.mock.calls.length]).toEqual([true, true, 0]);
    const { envs } = await generation.mock.results[0]!.value, [first, second] = [envs[0]!.id, envs[1]!.id];
    if (action === 'edit') click(envCheck(target, old)!);
    click(btn(target, 'Retry'));
    await until(() => envCheck(target, first) && envCheck(target, second), 'generated envs loaded');
    expect(btn(target, /^Select all generated/).disabled).toBe(false);
    if (action === 'edit') click(envCheck(target, first)!);
    expect([textOf(target).includes(action === 'edit' ? '1 environment queued for training' : '3 environments queued for training'), start().disabled]).toEqual([true, false]);
    click(start()); expect(launch.mock.calls[0]![0].env_ids.toSorted()).toEqual((action === 'edit' ? [second] : [old, first, second]).toSorted());
  });

  it('supports roving focus, all model families, deep-links, and unsupported-server gating', async () => {
    const { target: tNo } = openRoute('/rl', () => <Rl />, { api: 'no-rl' });
    await until(() => textOf(tNo).includes('Reinforcement learning is not enabled on this server'), 'unsupported rl');
    expect(q('[role="tablist"]', tNo)).toBeNull();

    const target = await openRl('normal');
    const cards = () => qa<HTMLButtonElement>('[data-base-model]', target);
    const stops = () => cards().filter((c) => c.tabIndex === 0).map((c) => c.dataset.baseModel);
    const selected = () => q<HTMLButtonElement>('[data-base-model][aria-checked="true"]', target);
    await until(selected, 'first model selected');
    expect(stops()).toEqual([selected()!.dataset.baseModel]);
    selected()!.focus(); fireKey(selected()!, 'ArrowRight');
    await until(() => selected() === cards()[1], 'next model');
    expect([document.activeElement === selected(), stops()]).toEqual([true, [selected()!.dataset.baseModel]]);
    for (const p of ['detect:', 'world:', 'omni:', 'omni-rl:']) expect(cards().some((el) => el.dataset.baseModel?.startsWith(p)), p).toBe(true);
    click(btn(target, 'Vision')); expect([selected(), stops()]).toEqual([null, [cards()[0]!.dataset.baseModel]]);
    cards()[0]!.focus(); fireKey(cards()[0]!, 'ArrowUp');
    await until(() => selected() === cards().at(-1), 'wrap to last');
    expect([document.activeElement === selected(), stops(), selected()!.dataset.baseModel]).toEqual([true, [selected()!.dataset.baseModel], expect.stringMatching(/^detect:/)]);
    const detectCard = q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!;
    expect(textOf(detectCard)).toContain('Transfer weights and adapt dynamics');
    click(detectCard); await until(() => detectCard.getAttribute('aria-checked') === 'true', 'detect selected');
    expect(textOf(target)).toContain('Auto weight-transfer + dynamics adaptation → RL');
  });

  it('supports deep-linked base models from Model and World pages', async () => {
    const api = new MockApi('normal', 0), targetDetect = (await api.models())[0]!;
    const { target: tDeep } = openRoute(`/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}`, () => <Rl />, { api, features: [RL_FEATURE] });
    const card = await until(() => q<HTMLButtonElement>(`[data-base-model="detect:${targetDetect.id}"]`, tDeep), 'pre-selected detect');
    await until(() => card.getAttribute('aria-checked') === 'true', 'pre-selected checked');
    expect(textOf(tDeep)).toContain(`Selected: ${targetDetect.name}`);
    const { target: tModel } = openRoute(`/models/${targetDetect.id}`, () => <Model />, { api, features: [RL_FEATURE] });
    const modelRl = await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`detect:${targetDetect.id}`)}"]`, tModel), 'model rl link');
    expect([textOf(modelRl), textOf(q(`a[href="#/models/compare?ids=${encodeURIComponent(targetDetect.id)}"]`, tModel))]).toEqual([expect.stringContaining('RL this model'), expect.stringContaining('Compare')]);
    const worldModels = (await api.worldModels()).filter((m) => m.imgsz > 0);
    const { target: tWorld } = openRoute('/world?tab=models', () => <World />, { api, features: ['world_models', RL_FEATURE] });
    expect(await until(() => q<HTMLAnchorElement>(`a[href="#/rl?base=${encodeURIComponent(`world:${worldModels[0]!.id}`)}"]`, tWorld), 'world rl link')).not.toBeNull();
  });

  it('generates/re-seeds envs, launches multi-env RL with validation, and saves a reusable policy', async () => {
    const api = new MockApi('normal', 0), genSpy = vi.spyOn(api, 'generateRlEnvs'), createSpy = vi.spyOn(api, 'createRlRun');
    const target = await openRl(api);
    await until(() => qa('[aria-label="Agent CLI"] [role="radio"]', target).length === 3 && qa('[data-rl-env-id]', target).length >= 3, 'agents and envs loaded');
    const radios = qa<HTMLButtonElement>('[aria-label="Agent CLI"] [role="radio"]', target);
    expect(radios.map(textOf)).toEqual(['Claude Code', 'Codex', 'Antigravity']);
    for (const name of ['Antigravity', 'Codex']) { const r = radios.find((x) => textOf(x) === name)!; click(r); expect(r.getAttribute('aria-checked'), name).toBe('true'); }
    click(q<HTMLButtonElement>('[data-base-model^="detect:"]', target)!);
    await until(() => q('#rl-adapt', target) !== null, 'adapt epochs visible');

    typeIn(q<HTMLTextAreaElement>('#rl-env-goal', target)!, 'Master fast evasion with moving decoys');
    typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '3');
    const beforeCount = qa('[data-rl-env-id]', target).length;
    click(btn(target, 'Generate 3 environments'));
    await until(() => genSpy.mock.calls.length === 1, 'generateRlEnvs called');
    expect(genSpy.mock.calls[0]![0]).toMatchObject({ agent: 'codex', goal: 'Master fast evasion with moving decoys', count: 3, difficulty_spread: 'curriculum' });
    await until(() => qa('[data-rl-env-id]', target).length === beforeCount + 3 && q('[data-rl-suite-summary]', target) !== null, '3 envs and rationale');
    expect(textOf(q('[data-rl-suite-summary]', target))).toContain('Codex synthesized a 3-environment curriculum suite');
    const selectedCards = qa('[data-rl-env-id].selected', target), src0 = q<HTMLImageElement>('img', selectedCards[0]!)!.src;
    expect([selectedCards.length, src0.includes('data:image/svg+xml')]).toEqual([3, true]);
    click(btn(selectedCards[0]!, 'Re-seed')); await until(() => q<HTMLImageElement>('img', selectedCards[0]!)!.src !== src0, 're-seeded');

    const dynaInput = q<HTMLInputElement>('#rl-dyna', target)!;
    expect([dynaInput.min, dynaInput.max]).toEqual(['1', '100']);
    typeIn(dynaInput, '0'); typeIn(q<HTMLInputElement>('#rl-iters', target)!, '3');
    click(btn(target, 'Start RL training'));
    await until(() => createSpy.mock.calls.length === 1, 'createRlRun called');
    expect([createSpy.mock.calls[0]![0].env_ids.length, createSpy.mock.calls[0]![0].dyna_rounds]).toEqual([3, 2]);
    const mon = () => q('[data-rl-run-monitor]', target);
    await until(() => mon() && textOf(mon()).includes('Transferred') && textOf(mon()).includes('Continue RL'), 'transfer and policy');
    expect(textOf(mon())).toContain('Per-environment evaluation return');
    click(btn(target, /^Policies/)); await until(() => q('[data-rl-tab="policies"]', target) !== null, 'policies tab');
    const policies = await api.rlPolicies();
    expect([policies.length >= 2, textOf(target).includes(policies[0]!.name)]).toEqual([true, true]);
  });

  it.each(['change base', 'edit selection', 'leave and return'] as const)(
    'keeps late environments in the gallery without changing the training selection (%s)',
    async (action) => {
      const api = new MockApi('normal', 0), held = deferred(), generate = api.generateRlEnvs.bind(api);
      const submitted = vi.spyOn(api, 'generateRlEnvs').mockImplementation(async (req) => { await held.promise; return generate(req); });
      const launch = vi.spyOn(api, 'createRlRun'), target = await openRl(api);
      const cards = () => qa('[data-rl-env-id]', target), pick = await until(() => envCheck(target, 'rlenv_seed_occl'), 'env ready'), initial = cards().length;
      if (action !== 'edit selection') click(pick);
      typeIn(q<HTMLInputElement>('#rl-env-count', target)!, '2'); click(btn(target, 'Generate 2 environments'));
      expect(submitted).toHaveBeenCalledOnce();
      if (action === 'change base') click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', target)!);
      else if (action === 'edit selection') click(pick);
      else {
        click(btn(target, /^Policies/)); await until(() => q('[data-rl-tab="policies"]', target), 'policies');
        click(btn(target, 'Studio')); await until(() => q('[data-rl-tab="studio"]', target), 'studio');
      }
      held.resolve(); await until(() => cards().length === initial + 2, 'saved envs appear');
      expect([qa('[data-rl-env-id].selected', target).map((el) => el.getAttribute('data-rl-env-id')), autoToast()]).toEqual([['rlenv_seed_occl'], false]);
      if (action !== 'edit selection') expect(q('[data-rl-suite-summary]', target)).toBeNull();
      click(btn(target, 'Start RL training')); expect(launch.mock.calls[0]![0].env_ids).toEqual(['rlenv_seed_occl']);
    },
  );

  it('guards launch selection across concurrent checkpoint registration and ignores late generation errors', async () => {
    const api = new MockApi('normal', 0), register = api.registerRlBaseModel.bind(api), generate = api.generateRlEnvs.bind(api);
    const checkpoint = deferred<RlBaseModel>(), batch = deferred<GenerateRlEnvsResponse>();
    const registration = vi.spyOn(api, 'registerRlBaseModel').mockReturnValueOnce(checkpoint.promise);
    const generation = vi.spyOn(api, 'generateRlEnvs').mockReturnValueOnce(batch.promise);
    const launch = vi.spyOn(api, 'createRlRun'), target = await openRl(api);
    click(await until(() => envCheck(target, 'builtin_arena_chase'), 'arena ready'));
    click(btn(target, 'Generate 4 environments')); click(btn(target, 'Register .folo checkpoint'));
    typeIn(q<HTMLInputElement>('#rl-reg-path', target)!, 'replacement.folo'); click(btn(target, 'Register checkpoint'));
    const [suite, model] = [await generate(generation.mock.calls[0]![0]), await register(registration.mock.calls[0]![0])];
    checkpoint.resolve(model); batch.resolve(suite);
    await until(() => q(`[data-base-model="${model.id}"][aria-checked="true"]`, target) && q(`[data-rl-env-id="${suite.envs[0]!.id}"]`, target), 'registered and batch');
    click(btn(target, 'Start RL training'));
    expect([launch.mock.calls[0]![0].base_model_id, launch.mock.calls[0]![0].env_ids, autoToast()]).toEqual([model.id, ['builtin_arena_chase'], false]);
    teardownRoute();

    const api2 = new MockApi('normal', 0), first = deferred(), second = deferred(), gen2 = api2.generateRlEnvs.bind(api2);
    const spy = vi.spyOn(api2, 'generateRlEnvs')
      .mockImplementationOnce(async () => { await first.promise; throw new Error('Old suite failed'); })
      .mockImplementationOnce(async (req) => { await second.promise; return gen2(req); });
    const t2 = await openRl(api2), submit = () => btn(t2, 'Generate 4 environments');
    click(submit()); click(q<HTMLButtonElement>('[data-base-model="detect:m_fast_n"]', t2)!); click(submit());
    expect(spy).toHaveBeenCalledTimes(2);
    first.resolve(); await flushMicro(); expect([textOf(t2).includes('Old suite failed'), submit().disabled]).toEqual([false, true]);
    second.resolve(); await until(() => qa('[data-rl-env-id].selected', t2).length === 4, 'new batch selected');
    expect(submit().disabled).toBe(false);
  });

  it('selects runs via Enter/Space on RlRunsTab without firing on nested buttons and reconciles stop without SSE', async () => {
    const api = new MockApi('normal', 0), seed = (await api.rlRuns())[0]!;
    let activeRun = runFixture(seed, { id: 'rlrun_runs_tab_stop', name: 'runs-tab-stop-target', status: 'running', phase: 'training_rl', phase_detail: 'Dyna round 2/2', iteration: 2, total_iterations: 5, mean_return: 8.4, best_return: 8.4 });
    const { closeSpy, events, eventsSpy, subscribed } = stubRunEvents(api);
    vi.spyOn(api, 'rlRuns').mockImplementation(async () => [structuredClone(activeRun), structuredClone(seed)]);
    const metricsSpy = emptyMetrics(api, activeRun);
    vi.spyOn(api, 'stopRlRun').mockImplementation(async (id) => { expect(id).toBe(activeRun.id); activeRun = stoppedRun(activeRun); return structuredClone(activeRun); });

    const { target } = openRoute('/rl?tab=runs', () => <Rl />, { api, features: [RL_FEATURE] });
    const mon = await until(() => q('[data-rl-run-monitor="rlrun_runs_tab_stop"]', target), 'monitor mounted');
    await until(subscribed, 'SSE subscribed');
    const rows = () => qa<HTMLTableRowElement>('[data-rl-tab="runs"] tbody tr', target);
    const monId = () => q('[data-rl-run-monitor]', target)?.getAttribute('data-rl-run-monitor');
    expect([monId(), rows()[0]!.getAttribute('aria-selected')]).toEqual([activeRun.id, 'true']);

    rows()[1]!.focus(); fireKey(rows()[1]!, 'Enter');
    await until(() => monId() === seed.id, 'Enter selects second run');
    rows()[0]!.focus();
    expect([fireKey(rows()[0]!, 'Enter', { ctrlKey: true }).defaultPrevented, monId()]).toEqual([false, seed.id]);
    expect(fireKey(rows()[0]!, ' ').defaultPrevented).toBe(true);
    await until(() => monId() === activeRun.id, 'Space selects first run');
    const stopBtn = btn(rows()[0]!, 'Stop'); stopBtn.focus();
    expect([fireKey(stopBtn, 'Enter').defaultPrevented, fireKey(stopBtn, ' ').defaultPrevented]).toEqual([false, false]);
    expect([qa('[data-rl-tab="runs"] thead th.hide-sm', target).some((th) => textOf(th) === 'Status'), q('.phone-status', rows()[0]!) !== null]).toEqual([true, true]);

    events().iteration?.(mkIter(1, 4.2, 5)); events().iteration?.(mkIter(2, 8.4, 5));
    await until(() => q('.sparks', q('[data-rl-run-monitor]', target)!) !== null, 'sparklines mounted');
    click(q<HTMLButtonElement>('button[aria-label="Stop runs-tab-stop-target"]', target)!);
    await until(() => statusText(q('[data-rl-run-monitor]', target)!) === 'Stopped', 'reconciles to Stopped');
    const curMon = q('[data-rl-run-monitor]', target)!;
    expect([hasStop(curMon), textOf(q('.prog-head', curMon)).includes('Dyna round 2/2'), q('.sparks', curMon) !== null, closeSpy.mock.calls.length, eventsSpy.mock.calls.length, metricsSpy.mock.calls.length])
      .toEqual([false, false, true, 2, 2, 3]);
  });

  it('handles SSE lifecycle, reconnect dedup, phase-regression guards, and terminal phaseDetail clearing', async () => {
    const api = new MockApi('normal', 0), seed = (await api.rlRuns())[0]!;
    const queuedRun = runFixture(seed, { id: 'rlrun_queued_sse', name: 'queued-sse-run', status: 'queued', phase: 'queued', phase_detail: 'Waiting in FIFO queue' });
    let curRun: RlRun = queuedRun, curMetrics: RlRunMetrics = { run_id: queuedRun.id, iterations: [], env_scores: [] };
    const runSpy = vi.spyOn(api, 'rlRun').mockImplementation(async () => structuredClone(curRun));
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(curMetrics));
    const { target, events, closeSpy, onRefresh } = await monitor(api, queuedRun);
    expect([statusText(target), metricsSpy.mock.calls.length]).toEqual(['Queued', 1]);
    events().status?.({ status: 'running', error: null }); await until(() => statusText(target) === 'Running', 'Running');
    events().iteration?.(mkIter(1, 5.5)); await until(() => textOf(target).includes('1 / 3 iterations'), 'iter 1');
    curRun = { ...queuedRun, status: 'running', phase: 'training_rl', iteration: 2, mean_return: 9.25, best_return: 9.25 };
    curMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25)], env_scores: [] };
    events().reconnect?.(); await until(() => textOf(target).includes('2 / 3 iterations'), 'reconnect dedup');
    expect([statusText(target), runSpy.mock.calls.length, metricsSpy.mock.calls.length, closeSpy.mock.calls.length]).toEqual(['Training RL', 1, 2, 0]);
    curRun = arenaResult(queuedRun, 14.8, 'rlpol_finished_sse');
    curMetrics = { run_id: queuedRun.id, iterations: [mkIter(1, 5.5), mkIter(2, 9.25), mkIter(3, 14.8)], env_scores: curRun.env_scores };
    events().status?.({ status: 'completed', error: null });
    expect([closeSpy.mock.calls.length, onRefresh.mock.calls.length]).toEqual([1, 1]);
    await until(() => textOf(target).includes('Continue RL'), 'policy reconciled');
    expect([statusText(target), textOf(target).includes('3 / 3 iterations'), textOf(target).includes('Arena Chase')]).toEqual(['Done', true, true]);
    teardownRoute();

    const phaseRun = runFixture(seed, { id: 'rlrun_phase_guard', name: 'phase-guard-run', status: 'running', phase: 'collecting_episodes', phase_detail: 'Collecting 4 episodes/env', total_iterations: 2 });
    const runSpy2 = vi.spyOn(api, 'rlRun').mockResolvedValue(doneRun(phaseRun, 2, 13.5, 'rlpol_phase_reconciled'));
    emptyMetrics(api, phaseRun);
    const m2 = await monitor(api, phaseRun);
    m2.events().phase?.({ phase: 'preparing_base', detail: 'Stale prep' });
    m2.events().phase?.({ phase: 'adapting_dynamics', detail: 'Stale adapt' });
    expect([statusText(m2.target), textOf(q('.prog-head', m2.target)).includes('Collecting 4 episodes/env')]).toEqual(['Collecting episodes', true]);
    m2.events().phase?.({ phase: 'training_rl', detail: 'Training iter 1/2' });
    await until(() => statusText(m2.target) === 'Training RL', 'training_rl');
    m2.events().phase?.({ phase: 'collecting_episodes', detail: 'Out-of-order collect' });
    expect([statusText(m2.target), textOf(q('.prog-head', m2.target)).includes('Training iter 1/2')]).toEqual(['Training RL', true]);
    m2.events().phase?.({ phase: 'done', detail: 'Finalizing' });
    await until(() => statusText(m2.target) === 'Done', 'reconciled Done');
    expect([runSpy2.mock.calls.length, m2.closeSpy.mock.calls.length, m2.onRefresh.mock.calls.length, textOf(m2.target).includes('Continue RL')]).toEqual([1, 1, 1, true]);
    teardownRoute();

    const termRun = runFixture(seed, { id: 'rlrun_term_detail', name: 'term-detail', status: 'running', phase: 'training_rl', phase_detail: 'Dyna round 2/2', iteration: 2, total_iterations: 4 });
    for (const kind of ['done', 'stopped'] as const) {
      const m = await monitor(api, termRun), head = () => textOf(q('.prog-head', m.target));
      if (kind === 'done') m.events().done?.({ mean_return: 11.2, best_return: 11.2, policy_id: 'rlpol_done_clear' }); else m.events().stopped?.({});
      await until(() => head().includes(kind === 'done' ? 'Done' : 'Stopped'), `${kind} clears phaseDetail`);
      expect(head(), kind).not.toContain('Dyna round 2/2');
      teardownRoute();
    }
  });

  it('reconciles external props.run updates, guards stale polls, and handles late failed/policy updates', async () => {
    const api = new MockApi('normal', 0), seed = (await api.rlRuns())[0]!;
    const queuedRun = runFixture(seed, { id: 'rlrun_reconcile', name: 'reconcile-run', status: 'queued', phase: 'queued', phase_detail: 'Waiting in FIFO queue', transfer: null });
    const metricsSpy = emptyMetrics(api, queuedRun);
    const { target, events, eventsSpy, closeSpy, onRefresh, setRun } = await monitor(api, queuedRun);

    events().status?.({ status: 'running', error: null });
    events().phase?.({ phase: 'training_rl', detail: 'Iteration 2/3 · live', transfer: { source_task: 'omni', loaded_tensors: 52, total_tensors: 56 } });
    events().iteration?.(mkIter(1, 5.5)); events().iteration?.(mkIter(2, 11.25));
    await until(() => q('.sparks', target) !== null, 'sparklines visible');

    // Stale polls do not regress live state
    const poll = (phase_detail: string, iteration: number, score: number): RlRun => ({ ...queuedRun, status: 'running', phase: 'training_rl', phase_detail, iteration, mean_return: score, best_return: score });
    setRun({ ...queuedRun }); setRun(poll('Stale iter 1', 1, 5.5));
    expect([eventsSpy.mock.calls.length, closeSpy.mock.calls.length, statusText(target), textOf(q('.prog-head', target)).includes('Iteration 2/3 · live'), textOf(target).includes('11.25')]).toEqual([1, 0, 'Training RL', true, true]);

    // Non-terminal forward poll updates phase without tearing down SSE
    setRun({ ...queuedRun, status: 'running', phase: 'evaluating', phase_detail: 'Evaluating across 2 envs', iteration: 2, mean_return: 11.25, best_return: 11.25 });
    expect([eventsSpy.mock.calls.length, closeSpy.mock.calls.length, statusText(target), textOf(q('.prog-head', target)).includes('Evaluating across 2 envs'), metricsSpy.mock.calls.length]).toEqual([1, 0, 'Evaluating', true, 1]);

    // Terminal external update closes SSE, notifies once, removes Stop, surfaces policy & scores; subsequent stale poll is ignored
    setRun(arenaResult(queuedRun, 16.4, 'rlpol_ext_done'));
    setRun(arenaResult(queuedRun, 16.4, 'rlpol_ext_done'));
    setRun(poll('Stale running poll', 2, 11.25));
    const body = textOf(target);
    expect([closeSpy.mock.calls.length, onRefresh.mock.calls.length, statusText(target), hasStop(target), body.includes('Continue RL'), body.includes('Download policy.folo'), body.includes('Arena Chase'), body.includes('16.4'), q('.sparks', target) !== null])
      .toEqual([1, 1, 'Done', false, true, true, true, true, true]);

    // Late failed + late policy attachment + conflicting terminal ignored
    const failedBase: RlRun = { ...queuedRun, id: 'rlrun_ext_fail', status: 'running', phase: 'training_rl', error: null };
    setRun(failedBase);
    setRun({ ...failedBase, status: 'failed', phase: 'failed', phase_detail: 'Diverged', error: 'Gradient exploded' });
    expect([statusText(target), textOf(target).includes('Gradient exploded'), hasStop(target)]).toEqual(['Failed', true, false]);
    const doneNoPol: RlRun = { ...seed, id: 'rlrun_done_late_policy', name: 'late-policy', status: 'done', phase: 'done', phase_detail: null, policy_id: null, error: null };
    setRun(doneNoPol);
    expect([statusText(target), textOf(target).includes('Gradient exploded'), textOf(target).includes('Continue RL')]).toEqual(['Done', false, false]);
    setRun({ ...doneNoPol, policy_id: 'rlpol_attached_later' });
    expect([textOf(target).includes('Continue RL'), textOf(target).includes('Download policy.folo')]).toEqual([true, true]);
    setRun({ ...doneNoPol, status: 'failed', phase: 'failed', error: 'Conflicting error' });
    expect([statusText(target), textOf(target).includes('Conflicting error')]).toEqual(['Done', false]);
  });

  it('prevents cross-session stop races, backfills missed terminal metrics, and drops post-close/stale SSE frames', async () => {
    const api = new MockApi('normal', 0);
    const runA = runFixture((await api.rlRuns())[0]!, { id: 'rlrun_bf_a', name: 'stop-race-a', status: 'running', phase: 'training_rl', phase_detail: 'Iter 0/2', total_iterations: 2 });
    const runB: RlRun = { ...runA, id: 'rlrun_bf_b', name: 'stop-race-b' };
    const iter1 = mkIter(1, 7.2, 2), iter2: RlRunIteration = { iteration: 2, total_iterations: 2, actor_loss: 0.111, critic_loss: 0.222, entropy: 0.777, mean_return: 14.2, elapsed_s: 2.0 };
    let metricsPayload: RlRunMetrics = { run_id: runA.id, iterations: [], env_scores: [] };
    const metricsSpy = vi.spyOn(api, 'rlRunMetrics').mockImplementation(async () => structuredClone(metricsPayload));
    const stopA = deferred<RlRun>(), stopB = deferred<RlRun>();
    vi.spyOn(api, 'stopRlRun').mockReturnValueOnce(stopA.promise).mockReturnValueOnce(stopB.promise);
    const { target, events, eventsSpy, closeSpy, setRun } = await monitor(api, runA);

    // Cross-session stop race A -> B
    click(btn(target, 'Stop')); expect(btn(target, 'Stop').disabled).toBe(true);
    const staleA = events();
    setRun(runB); expect(btn(target, 'Stop').disabled).toBe(false);
    const handlersB = events();
    staleA.failed?.({ error: 'Stale A failure' });
    expect([eventsSpy.mock.calls.length, statusText(target), textOf(target).includes('Stale A failure')]).toEqual([2, 'Training RL', false]);
    click(btn(target, 'Stop')); expect(btn(target, 'Stop').disabled).toBe(true);
    stopA.resolve(stoppedRun(runA)); await flushMicro();
    expect([statusText(target), btn(target, 'Stop').disabled, toast.items.some((t) => String(t.title).includes('Stopped stop-race-a.'))]).toEqual(['Training RL', true, true]);
    stopB.resolve(stoppedRun(runB));
    await until(() => statusText(target) === 'Stopped', 'B stopped');
    expect([hasStop(target), closeSpy.mock.calls.length]).toEqual([false, 2]);

    // Backfill missed terminal iteration metrics + post-close frames dropped on A
    setRun(runA); const freshA = events();
    handlersB.failed?.({ error: 'Stale B failure' });
    expect(textOf(target)).not.toContain('Stale B failure');
    freshA.iteration?.(iter1); freshA.done?.({ mean_return: 14.2, best_return: 14.2, policy_id: 'rlpol_bf_a' });
    await until(() => statusText(target) === 'Done', 'A done');
    metricsPayload = { run_id: runA.id, iterations: [iter1, iter2], env_scores: [] };
    setRun(doneRun(runA, 2, 14.2, 'rlpol_bf_a'));
    await until(() => q('.sparks', target) !== null && textOf(target).includes('0.111'), 'iter 2 backfilled');
    const callsAfterBackfill = metricsSpy.mock.calls.length;
    setRun(doneRun(runA, 2, 14.2, 'rlpol_bf_a')); await flushMicro();
    expect([textOf(target).includes('0.222'), textOf(target).includes('0.777'), metricsSpy.mock.calls.length]).toEqual([true, true, callsAfterBackfill]);

    freshA.phase?.({ phase: 'evaluating', detail: 'Late phase' });
    freshA.failed?.({ error: 'Late failure' });
    expect([statusText(target), textOf(target).includes('Late phase'), textOf(target).includes('Late failure')]).toEqual(['Done', false, false]);
  });
});
