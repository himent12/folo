// @vitest-environment happy-dom
// Component and end-to-end route tests for `#/world` (World Models & Interactive World Playground).
import { afterEach, describe, expect, it } from 'vitest';
import {
  btn, chooseOpt, click, fireKey, openRoute, q, qa, stubDialogEnv, submitForm, teardownRoute, textOf, typeIn, until,
} from './routeTestHarness.testing';
import World from './World';

afterEach(teardownRoute);

describe('World Models route (#/world)', () => {
  it('renders clean feature-gated empty state when server lacks world_models', async () => {
    const { target } = openRoute('/world', () => <World />, { api: 'no-world' });
    await until(() => textOf(target).includes('World models are not enabled on this server'), 'unsupported state');
    expect(q('[role="tablist"]', target)).toBeNull();
  });

  it('Playground tab: steps discrete actions, responds to keyboard when enabled, resets, and compares counterfactuals without mutating live step', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-tab="playground"] canvas', target), 'playground canvas');
    await until(() => q('[aria-label="Discrete actions"] button:not([disabled])', target), 'enabled discrete action pad');

    const stepVal = () => textOf(qa('[aria-label="Live rollout telemetry"] .stat .value', target)[0]);

    // Verify browser WebGPU/CPU buttons are disabled cleanly in mock mode
    const webgpuRadio = qa<HTMLButtonElement>('[role="radio"]', target).find((b) => textOf(b) === 'WebGPU');
    expect(webgpuRadio?.disabled).toBe(true);

    // Step once via clickable discrete action button
    const rightBtn = qa<HTMLButtonElement>('[aria-label="Discrete actions"] button', target).find((b) => textOf(b).startsWith('right'))!;
    click(rightBtn);
    await until(() => stepVal() === '1', 'step 1');

    // Keyboard shortcut (ArrowUp / w) triggers another step when keyboard capture is on
    fireKey(window, 'ArrowUp');
    await until(() => stepVal() === '2', 'step 2 via keyboard');

    // Toggle keyboard capture off: ArrowRight should NOT advance step
    const kbdSwitch = q<HTMLInputElement>('input[role="switch"]', target)!;
    click(kbdSwitch);
    expect(kbdSwitch.checked).toBe(false);
    fireKey(window, 'ArrowRight');
    await new Promise((r) => setTimeout(r, 30));
    expect(stepVal()).toBe('2');

    // Compare Counterfactuals renders side-by-side branches WITHOUT advancing live step beyond 2
    click(btn(target, /Compare Counterfactuals/));
    await until(() => qa('[data-counterfactual-branches] .cf-branch', target).length >= 2, 'counterfactual branches');
    expect(stepVal()).toBe('2');

    // Reset returns step to 0
    click(btn(target, 'Reset'));
    await until(() => stepVal() === '0', 'reset to step 0');

    // Switch to continuous model (drive-world-n-best) and verify continuous sliders + Step action button
    const modelSel = q<HTMLSelectElement>('#world-model-select', target)!;
    chooseOpt(modelSel, 'wm_drive_n');
    await until(() => qa('input[type="range"]', target).length >= 2 && !btn(target, 'Step action').disabled, 'continuous sliders ready');
    click(btn(target, 'Step action'));
    await until(() => stepVal() === '1', 'continuous step 1');
  });

  it('Datasets tab: scrubs episodes and generates a synthetic world dataset', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=datasets', () => <World />, { api: 'normal' });
    await until(() => q('[data-episode-inspector]', target), 'episode inspector');
    expect(textOf(target)).toContain('arena-64');

    // Scrub forward one frame
    click(q<HTMLButtonElement>('button[aria-label="Next frame"]', target)!);
    await until(() => textOf(q('[data-episode-inspector]', target)).includes('1 /'), 'frame 1');

    // Open Generate Synthetic dialog and create a new dataset
    click(btn(target, 'Generate Synthetic'));
    await until(() => q('dialog[open]', target), 'synthetic dialog');
    typeIn(q<HTMLInputElement>('#synth-name', target)!, 'qa-breakout');
    await submitForm(q('dialog[open]', target)!);
    await until(() => textOf(target).includes('qa-breakout'), 'new synthetic dataset');
  });

  it('Runs tab: shows live SSE run detail, launches a new world run, and stops an active run', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=runs', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-run-detail]', target), 'run detail');
    expect(textOf(target)).toContain('arena-world-n-live');
    expect(textOf(q('[data-world-run-detail]', target))).toContain('1-step');

    // Launch a new world training run
    click(btn(target, 'New World Run'));
    await until(() => q('dialog[open]', target), 'new world run dialog');
    typeIn(q<HTMLInputElement>('#wrun-name', target)!, 'arena-ci-run');
    await submitForm(q('dialog[open]', target)!);
    await until(() => textOf(target).includes('arena-ci-run'), 'created world run');

    // Stop the newly launched active run
    click(q<HTMLButtonElement>('button[aria-label="Stop arena-ci-run"]', target)!);
    await until(() => q('button[aria-label="Delete arena-ci-run"]', target), 'stopped run shows delete');
  });

  it('Models tab: evaluates model with horizon decay table, exports weights, and opens in Playground', async () => {
    stubDialogEnv();
    const { target } = openRoute('/world?tab=models', () => <World />, { api: 'normal' });
    await until(() => q('[data-world-eval-report]', target), 'model eval report');
    expect(textOf(target)).toContain('arena-world-s-best');

    // Run Evaluate
    click(btn(target, 'Run Evaluate'));
    await until(() => textOf(q('[data-world-eval-report]', target)).includes('16-step'), 'horizon decay 16-step');

    // Open Export dialog and export f16
    click(q<HTMLButtonElement>('button[aria-label="Export arena-world-s-best"]', target)!);
    await until(() => q('dialog[open]', target), 'export dialog');
    click(btn(q('dialog[open]', target)!, 'Export'));
    await until(() => textOf(q('dialog[open]', target)).includes('folo-f16'), 'export result');
    click(btn(q('dialog[open]', target)!, 'Close'));

    // Open breakout model in Playground
    const breakoutRow = qa('tbody tr', target).find((tr) => textOf(tr).includes('breakout-world-n'))!;
    click(btn(breakoutRow, 'Playground'));
    await until(() => q('[data-world-tab="playground"] canvas', target), 'switched to playground');
    expect(q<HTMLSelectElement>('#world-model-select', target)?.value).toBe('wm_breakout_n');
  });
});
