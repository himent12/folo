// @vitest-environment happy-dom
// Run › Config panel: resolved settings, seed bounds, CLI copy, and phone essential fold.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { resolveTrain } from '$lib/api/mock/runs';
import type { ResolvedTrain, TrainConfig } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import ConfigPanel, { type ConfigPanelProps } from './ConfigPanel';
import { createDomEnv, findControl, makeConfig, mockClipboard } from './testHelpers';

const env = createDomEnv();
const config = makeConfig();
afterEach(() => env.teardown());

function mountPanel(props: Partial<ConfigPanelProps> = {}) {
  env.mount(() => <ConfigPanel config={config} {...props} />);
}

function rows(resolved: ResolvedTrain | null, cfg: TrainConfig = config) {
  mountPanel({ config: cfg, resolved, compact: true });
  return Object.fromEntries([...env.target.querySelectorAll('dt')].map((dt) => [dt.firstChild?.textContent?.trim(), dt.nextElementSibling as HTMLElement]));
}

describe('ConfigPanel', () => {
  it('formats exact vs oversized seeds and omits inexact seeds from Copy JSON', async () => {
    expect(rows(null, { ...config, seed: 4294967296 })['Seed']?.textContent).toBe('4294967296');
    expect(rows(null, { ...config, seed: 2 ** 53 })['Seed']?.textContent).toBe('Over 9,007,199,254,740,991');

    rows(null, { ...config, seed: 18446744073709551615 });
    const write = mockClipboard();
    const show = vi.spyOn(toast, 'success');
    findControl(env.target, 'Copy JSON').click();
    await vi.waitFor(() => expect(show).toHaveBeenCalled());
    const copied = JSON.parse(write.mock.calls[0]![0]!) as Record<string, unknown>;
    expect('seed' in copied).toBe(false);
    expect(copied.epochs).toBe(100);
    expect(show.mock.calls[0]![1]).toContain('Its seed is left out: it is over 9,007,199,254,740,991, more than Studio can copy exactly.');
  });

  it('shows resolved optimizer, LR, accumulation, warmup, EMA, sans names, and unresolved request defaults', () => {
    const full = resolveTrain(config, 1920, 8, 120);
    const r = rows(full);
    expect(r['Optimizer']?.textContent).toBe('MuSGD (auto)');
    expect(r['Initial LR']?.textContent).toBe('0.01');
    expect(r['Batch']?.textContent).toBe('16');
    expect(r['Effective batch']?.textContent).toBe('64 (4 × 16)');
    expect(r['Warmup']?.textContent).toBe('360 optimizer steps (3 epochs)');
    expect(r['LR decay']?.textContent).toBe('Linear to 1%');
    expect(r['Momentum']?.textContent).toBe('0.937');
    expect(r['Weight decay']?.textContent).toBe('0.0005');
    expect(r['EMA']?.textContent).toBe('window 10000 steps');

    const { ema_decay: _, ema_tau: __, ...older } = full;
    expect(rows(older)['EMA']).toBeUndefined();
    expect(rows(null)['EMA']).toBeUndefined();

    const sans = rows(null, { ...config, weights: 'D:/runs/shapes/best.folo' });
    expect([sans['Model']?.textContent, sans['Device']?.textContent]).toEqual(['folo-s', 'gpu:0']);
    expect(['Model', 'Device', 'Dataset'].map((k) => !!sans[k]?.querySelector('.mono'))).toEqual([false, false, false]);

    const unres = rows(null);
    expect(unres['Optimizer']?.textContent).toBe('Auto');
    expect(unres['Optimizer']?.previousElementSibling?.querySelector('.sub')).not.toBeNull();
    expect([unres['Initial LR']?.textContent, unres['Batch']?.textContent, unres['Warmup']]).toEqual(['0.01', '16', undefined]);
  });

  it('shows capped close mosaic, precision, and head (plus defaults)', () => {
    const short = { ...config, epochs: 15, amp: true, head: 'o2o' as const };
    const r = rows(resolveTrain(short, 1920, 8, 120), short);
    expect(r['Close mosaic']?.textContent).toBe('last 7 epochs (requested 10)');
    expect(r['Close mosaic']?.querySelector('.ui-note')?.textContent).toBe('(requested 10)');
    expect(r['Precision']?.textContent).toBe('Mixed precision (f16)');
    expect(r['Head']?.textContent).toBe('End-to-end (no NMS)');

    const d = rows(null);
    expect([d['Close mosaic']?.textContent, d['Precision']?.textContent, d['Head']?.textContent]).toEqual(['last 10 epochs', 'f32', 'NMS (one-to-many)']);
  });
});

describe('ConfigPanel: CLI command and essential phone layout', () => {
  const line = "folo train --data D:/data/fasteners --model folo-s --name 'Bob''s run'";

  it('shows the server CLI in every layout, puts runId/Copy command in header with distinct icons, and copies verbatim', async () => {
    for (const layout of [{}, { compact: true }, { essential: true }]) {
      mountPanel({ cli: line, ...layout });
      expect(env.target.querySelector('.cli pre.line')?.textContent).toBe(line);
      expect(env.target.querySelector('.cli pre.line')?.getAttribute('aria-label')).toBe('PowerShell command');
    }
    const write = mockClipboard();
    findControl(env.target.querySelector('.cli')!, 'Copy command').click();
    await Promise.resolve();
    expect(write).toHaveBeenCalledWith(line);

    mountPanel({ cli: null });
    expect(env.target.querySelector('.cli')).toBeNull();

    mountPanel({ cli: line, runId: 'run_7d1e' });
    const header = env.target.querySelector('#config header')!;
    expect(header.querySelector('.run-id')?.textContent).toBe('run_7d1e');
    const buttons = [...header.querySelectorAll<HTMLButtonElement>('button')];
    expect(buttons).toHaveLength(2);
    const svgs = buttons.map((b) => b.querySelector('svg')?.innerHTML ?? '');
    expect(svgs[0]).toBeTruthy();
    expect(svgs[1]).toBeTruthy();
    expect(svgs[0]).not.toBe(svgs[1]);
    expect(env.target.querySelector('.cli .shell')?.textContent).toBe("In PowerShell (for the server's machine):");

    const ok = vi.spyOn(toast, 'success');
    findControl(header, 'Copy command').click();
    await vi.waitFor(() => expect(ok).toHaveBeenCalledWith('PowerShell command copied', "The run's folo train command, for the server's machine."));
    expect(write).toHaveBeenCalledWith(line);

    mountPanel({ cli: null, runId: 'run_7d1e' });
    expect([...env.target.querySelectorAll('#config header button')].map((b) => b.getAttribute('aria-label') ?? b.textContent?.trim())).toEqual(['Copy JSON']);
  });

  it('shows a phone the six essential settings and folds the rest closed', () => {
    mountPanel({ essential: true, resolved: null });
    const lists = [...env.target.querySelectorAll('dl')].map((dl) => ({
      fold: dl.closest('details')?.querySelector('summary')?.textContent ?? null,
      group: dl.querySelector('.group')?.textContent ?? null,
      keys: [...dl.querySelectorAll('dt')].map((dt) => dt.firstChild?.textContent?.trim()),
    }));
    expect(lists[0]).toEqual({ fold: null, group: null, keys: ['Dataset', 'Model', 'Epochs', 'Batch', 'Image size', 'Device'] });
    expect(lists.slice(1).map((l) => l.fold)).toEqual(['More training settings', 'Augmentation']);
    expect(env.target.querySelectorAll('details[open]')).toHaveLength(0);
  });
});
