// @vitest-environment happy-dom
// New run CLI command preview: GPU VRAM auto-batch preview and cloud CLI flag parity without mutating POST payloads.
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { prefs } from '$lib/prefs';
import { splitCliFlags, withAutoBatch } from '$lib/trainCli';
import CliCommand from './CliCommand';
import { chooseOpt, mountComponent, mountRunNew, onTeardown, stubClipboard, submitForm, teardownRunNew, typeIn, until } from './testHelpers';

afterEach(teardownRunNew);

describe('CliCommand auto-batch & cloud CLI preview', () => {
  it('appends --set auto_batch=true cleanly and idempotently in withAutoBatch', () => {
    const baseParts = ['folo train', '--data D:/shapes', '--batch 16'];
    const baseLine = baseParts.join(' ');
    const first = withAutoBatch(baseParts, baseLine);
    expect(first.line).toBe('folo train --data D:/shapes --batch 16 --set auto_batch=true');
    expect(first.parts.at(-1)).toBe('--set auto_batch=true');
    expect(withAutoBatch(first.parts, first.line)).toEqual(first);

    const trickyLine = "folo train --data 'D:/datasets --set auto_batch=true backup' --batch 16";
    const trickyParts = splitCliFlags(trickyLine);
    expect(trickyParts).toEqual(['folo train', "--data 'D:/datasets --set auto_batch=true backup'", '--batch 16']);
    const withOverride = withAutoBatch(trickyParts, trickyLine);
    expect(withOverride.line).toBe(`${trickyLine} --set auto_batch=true`);
    expect(withOverride.parts.at(-1)).toBe('--set auto_batch=true');
  });

  it('toggles --set auto_batch=true in preview & clipboard copy and disables on CPU', async () => {
    const onCpu = signal(false);
    const baseParts = ['folo train', '--data D:/shapes', '--model folo-s', '--epochs 100', '--batch 16', '--imgsz 640'];
    const baseLine = baseParts.join(' ');
    const { target } = mountComponent(() => <CliCommand cliParts={baseParts} cli={baseLine} cliPlaceholder={null} onCpu={onCpu.get()} />);

    const toggle = target.querySelector<HTMLInputElement>('[data-auto-batch-toggle]')!;
    expect([toggle.checked, toggle.disabled]).toEqual([false, false]);
    expect(target.querySelector('.cli code')?.textContent).not.toContain('--set auto_batch=true');

    toggle.checked = true;
    toggle.dispatchEvent(new Event('change', { bubbles: true }));
    flush();
    expect(target.querySelector('.cli code')?.textContent).toContain('--set auto_batch=true');
    expect(target.querySelector('[data-auto-batch-note]')?.textContent).toContain('CLI-only');

    const write = stubClipboard();
    target.querySelector<HTMLButtonElement>('button[aria-label="Copy command"]')!.click();
    await Promise.resolve();
    expect(write).toHaveBeenCalledWith(`${baseLine} --set auto_batch=true`);

    onCpu.set(true);
    flush();
    expect([toggle.disabled, toggle.checked]).toEqual([true, false]);
    expect(target.querySelector('.cli code')?.textContent).not.toContain('--set auto_batch=true');
  });

  it('never alters POST /api/runs TrainConfig payload when Auto-batch VRAM CLI preview is checked in RunNew', async () => {
    const { api, target } = await mountRunNew({ waitFor: 'dataset' });
    const toggle = await until(() => {
      const t = target.querySelector<HTMLInputElement>('[data-auto-batch-toggle]');
      return t && !t.disabled ? t : null;
    }, 'enabled auto-batch toggle');
    toggle.checked = true;
    toggle.dispatchEvent(new Event('change', { bubbles: true }));
    flush();
    expect(target.querySelector('.cli code')?.textContent).toContain('--set auto_batch=true');

    const create = vi.spyOn(api, 'createRun');
    await submitForm(target);
    expect(create).toHaveBeenCalledOnce();
    const payload = create.mock.calls[0]![0];
    expect(payload.batch).toBe(16);
    expect('auto_batch' in payload).toBe(false);
  });

  it('syncs cloud --cloud/--offer/--max-preempt-retries CLI preview, disables Auto-batch VRAM, and sends max_preempt_retries only to createRun', async () => {
    const { api, target } = await mountRunNew({ waitFor: 'dataset' });
    const estimateSpy = vi.spyOn(api, 'estimateRun');
    const createSpy = vi.spyOn(api, 'createRun');

    await until(() => target.querySelector('select#runon option[value="cc_4d2a"]'), 'cloud connection');
    chooseOpt(target, 'select#runon', 'cc_4d2a');
    await until(() => target.querySelector('input#preempt') && target.querySelector('.cli code')?.textContent?.includes('--cloud cc_4d2a'), 'cloud CLI');

    expect(target.querySelector<HTMLInputElement>('[data-auto-batch-toggle]')!.disabled).toBe(true);
    expect(target.querySelector('.cli code')?.textContent).not.toContain('--set auto_batch=true');
    expect(target.querySelector('.cli code')?.textContent).not.toContain('--max-preempt-retries');

    typeIn(target, 'input#preempt', '21');
    expect(target.querySelector('.cli code')).toBeNull();
    expect(target.querySelector('.cli .cli-note')?.textContent).toMatch(/0.*20/);

    typeIn(target, 'input#preempt', '3');
    typeIn(target, 'input#hours', '0');
    expect(target.querySelector('.cli code')).toBeNull();
    typeIn(target, 'input#hours', '12');

    const prevServer = prefs.serverUrl;
    onTeardown(() => {
      prefs.serverUrl = prevServer;
    });
    prefs.serverUrl = 'http://gpu-box:7878';
    typeIn(target, 'input#preempt', '0');

    const cloudCode = target.querySelector('.cli code')?.textContent ?? '';
    expect(cloudCode).toContain('--max-preempt-retries 0');
    expect(cloudCode).toContain('--server http://gpu-box:7878');
    expect(cloudCode).toMatch(/--data ds_\w+/);
    expect(target.querySelector('.cli')?.textContent).toContain('FOLO_TOKEN');

    await submitForm(target);
    expect(createSpy).toHaveBeenCalledOnce();
    expect(createSpy.mock.calls[0]![0].compute?.connection_id).toBe('cc_4d2a');
    expect(createSpy.mock.calls[0]![1]).toEqual({ max_preempt_retries: 0 });
    for (const call of estimateSpy.mock.calls) {
      expect('max_preempt_retries' in (call[0] as unknown as Record<string, unknown>)).toBe(false);
    }
  });
});
