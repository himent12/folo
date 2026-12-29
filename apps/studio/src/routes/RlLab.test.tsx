// @vitest-environment happy-dom
import { signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Api } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import { FEATURE_WORLD_MODELS, FEATURE_WORLD_RL, type WorldRlExperiment } from '$lib/api/types';
import recording from '../../../../design/rl-example.json';
import { btn, chooseOpt, click, openRoute, q, teardownRoute, textOf, typeIn, until } from './routeTestHarness.testing';
import World from './World';
import RlResults from './world/RlResults';
import { DEFAULT_RL, signed } from './world/rlSession';

afterEach(teardownRoute);

const snapshot = (phase: 'collecting' | 'cancelled'): WorldRlExperiment =>
  ({ id: 'demo-request', config: DEFAULT_RL, phase, progress: 0, world_losses: [], curve: [], report: null, error: null });

describe('RL Lab', () => {
  it('labels the recorded simulator run and exposes transport controls without a training endpoint', async () => {
    const api = new MockApi('normal', 0), start = vi.spyOn(api, 'startWorldRl');
    const { target } = openRoute('/world?tab=rl', () => <World />, { api });
    const report = await until(() => q<HTMLElement>('[data-rl-report]', target), 'recording');
    const change = recording.report.trained_return - recording.report.baseline_return;
    const frames = recording.report.replay, moves = new Set(frames.map((f) => f.action)).size;
    expect([textOf(target).includes('Recorded example'), textOf(target).includes('Start experiment')]).toEqual([true, false]);
    for (const s of ['Simulator returns', 'Imagined return', change ? `${signed(change)} vs. start` : 'No change',
      'Model estimate with a curiosity bonus and critic values.', moves === 1 ? 'One move only' : `${moves} unique moves`]) {
      expect(textOf(report)).toContain(s);
    }
    const total = () => [...report.querySelectorAll('dt')].find((dt) => dt.textContent === 'Total')?.nextElementSibling?.textContent;
    expect([frames.length > 1, total(), recording.curve.length]).toEqual([true, signed(frames[0]!.reward), recording.config.iterations]);
    const image = () => q<HTMLImageElement>('img', report)!;
    expect(image().alt).toContain('step 1,');
    click(q<HTMLButtonElement>('[aria-label="Next step"]', report)!);
    expect(image().alt).toContain('step 2,');
    const slider = q<HTMLInputElement>('input[type="range"]', report)!;
    typeIn(slider, frames.length);
    expect([image().alt.includes(`step ${frames.length},`), textOf(report).includes('Replay'), total()])
      .toEqual([true, true, signed(frames.reduce((sum, f) => sum + f.reward, 0))]);
    const reward = btn(report, 'Next reward'), first = frames.findIndex((f) => f.reward !== 0);
    expect(first).toBeGreaterThanOrEqual(0);
    click(reward);
    expect(image().alt).toContain(`step ${first + 1},`);
    const gap = frames.findIndex((f, i) => !f.reward && frames.slice(i + 1).some((x) => x.reward));
    expect(gap).toBeGreaterThan(0);
    typeIn(slider, gap + 1);
    click(reward);
    expect(image().alt).toContain(`step ${frames.findIndex((f, i) => i > gap && f.reward !== 0) + 1},`);
    expect(start).not.toHaveBeenCalled();
  });

  it('stops playback and returns to the first frame when a report is replaced directly', async () => {
    const data = signal(recording as WorldRlExperiment);
    const { target } = openRoute('/world?tab=rl', () => <RlResults run={data.get()} />);
    const slider = () => q<HTMLInputElement>('input[type="range"]', target);
    await until(slider, 'replay controls');
    typeIn(slider()!, 3);
    click(btn(target, 'Play'));
    expect(textOf(target)).toContain('Pause');
    data.set({ ...data.peek(), report: { ...recording.report, replay: recording.report.replay.slice(0, 2) } });
    await until(() => slider()?.value === '1', 'new replay');
    expect([textOf(target).includes('Pause'), q<HTMLImageElement>('img', target)?.alt.includes('step 1,')]).toEqual([false, true]);
  });

  it('keeps the selected policy metric and keyboard focus when measured returns arrive', async () => {
    const run = signal<WorldRlExperiment>({ ...recording as WorldRlExperiment, phase: 'evaluating', report: null });
    const { target } = openRoute('/world?tab=rl', () => <RlResults run={run.get()} />);
    const metric = await until(() => q<HTMLSelectElement>('[aria-label="Training metric"]', target), 'learning curve');
    metric.focus(); chooseOpt(metric, 'entropy');
    expect(q('[data-rl-report]', target)).toBeNull();
    run.set(recording as WorldRlExperiment);
    await until(() => q('[data-rl-report]', target), 'measured results');
    expect([document.activeElement === metric, metric.value, textOf(target).includes('Higher entropy means less predictable actions.')]).toEqual([true, 'entropy', true]);
  });

  it('validates the seed and starts and stops the right server experiment', async () => {
    const api: Api = new MockApi('normal', 0), features = [FEATURE_WORLD_MODELS, FEATURE_WORLD_RL];
    vi.spyOn(api, 'system').mockResolvedValue({ ...await api.system(), features });
    const start = vi.spyOn(api, 'startWorldRl').mockResolvedValue(snapshot('collecting'));
    const stop = vi.spyOn(api, 'cancelWorldRl').mockResolvedValue(snapshot('cancelled'));
    const { target } = openRoute('/world?tab=rl', () => <World />, { api, mode: 'live', features });
    const input = await until(() => q<HTMLInputElement>('#rl-seed', target), 'seed input');
    typeIn(input, '4294967296');
    expect(btn(target, 'Start experiment').disabled).toBe(true);
    typeIn(input, '42');
    const control = btn(target, 'Start experiment');
    control.focus(); click(control);
    await until(() => textOf(target).includes('Stop experiment'), 'stop control');
    expect(start).toHaveBeenCalledWith(DEFAULT_RL, expect.stringMatching(/^[0-9a-f]{32}$/));
    expect([document.activeElement === btn(target, 'Stop experiment'), q('[data-rl-report]', target), input.disabled]).toEqual([true, null, true]);
    click(btn(target, 'Stop experiment'));
    await until(() => textOf(target).includes('Stopped'), 'cancellation');
    expect(stop).toHaveBeenCalledWith('demo-request');
    expect([document.activeElement === btn(target, 'Start experiment'), btn(target, 'Start experiment').disabled]).toEqual([true, false]);
  });
});
