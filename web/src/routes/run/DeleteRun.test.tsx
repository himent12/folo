// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Model } from '$lib/api/types';
import DeleteRun, { deleteWords } from './DeleteRun';
import { createDomEnv, findControl, until } from './testHelpers';

const env = createDomEnv();
const model = (id: string, name: string, run_id: string | null, bytes = 2 ** 20, source: Model['source'] = 'run') =>
  ({ id, name, run_id, bytes, source }) as Model;

beforeEach(() => env.setup({ mock: true }));
afterEach(() => env.teardown());

describe('deleteWords', () => {
  it('names saved models and size, excludes standalone files, and keeps uncounted copy while loading', () => {
    const w = deleteWords({ id: 'run_f6f1' }, [
      model('m_f6f1', 'shapes-n-best', 'run_f6f1', 6 * 2 ** 20),
      model('m_f6f1-last', 'shapes-n-last', 'run_f6f1', 6 * 2 ** 20),
      model('m_other', 'other-best', 'run_0000', 2 ** 20),
    ]);
    expect(w).toEqual({
      description: "Deletes the run, its metric history and its weights on disk: 2 models (shapes-n-best, shapes-n-last), 12.0 MiB. This can't be undone.",
      button: 'Delete run and 2 models',
    });
    expect(deleteWords({ id: 'run_f6f1' }, [model('copy', 'copy', 'run_f6f1', 10, 'file')])).toEqual({
      description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.",
      button: 'Delete run',
    });
    expect(deleteWords({ id: 'run_f6f1' }, [model('m_f6f1', 'n-best', 'run_f6f1', 1000)], 'metric').button).toBe('Delete run and 1 model');
    expect(deleteWords({ id: 'run_f6f1' }, undefined)).toEqual({
      description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.",
      button: 'Delete run',
    });
  });
});

describe('DeleteRun', () => {
  it('fetches models fresh on each open and keeps uncounted copy while loading or offline', async () => {
    let answer!: (m: Model[]) => void;
    const models = vi.spyOn(hub.api, 'models').mockImplementation(() => new Promise((r) => (answer = r)));
    const run = signal<{ id: string; name: string } | null>(null);
    env.mount(() => <DeleteRun run={run.get()} onclose={() => run.set(null)} />);
    expect(models).not.toHaveBeenCalled();

    run.set({ id: 'run_f6f1', name: 'shapes-n' });
    flushSync();
    expect(models).toHaveBeenCalledTimes(1);
    const text = () => document.querySelector('dialog')!.textContent!;
    expect(text()).toContain('Its weights and models are deleted too.');
    expect(text()).not.toContain('no saved weights');

    answer([model('m_f6f1', 'shapes-n-best', 'run_f6f1'), model('m_f6f1-last', 'shapes-n-last', 'run_f6f1')]);
    await until(() => text().includes('2 models (shapes-n-best, shapes-n-last)'), 'models loaded');
    expect(text()).toContain('Delete run and 2 models');

    run.set(null);
    flushSync();
    run.set({ id: 'run_f6f1', name: 'shapes-n' });
    flushSync();
    expect(models).toHaveBeenCalledTimes(2);
    expect(text()).toContain('Its weights and models are deleted too.');
    answer([]);
    await until(() => text().includes('It has no saved weights.'), 'empty models');

    models.mockRejectedValue(new Error('offline'));
    env.mount(() => <DeleteRun run={{ id: 'run_f6f1', name: 'shapes-n' }} onclose={() => {}} />);
    await Promise.resolve();
    await Promise.resolve();
    flushSync();
    expect(document.querySelector('dialog')!.textContent).toContain('Its weights and models are deleted too.');
  });

  it('locks dismissal and blocks double-submit while deletion is in flight', async () => {
    let finishDelete!: () => void;
    const del = vi.spyOn(hub.api, 'deleteRun').mockImplementation(() => new Promise<void>((r) => (finishDelete = r)));
    vi.spyOn(hub.api, 'models').mockResolvedValue([]);
    const run = signal<{ id: string; name: string } | null>({ id: 'run_f6f1', name: 'shapes-n' });
    const onclose = vi.fn(() => run.set(null));
    const ondeleted = vi.fn();
    env.mount(() => <DeleteRun run={run.get()} onclose={onclose} ondeleted={ondeleted} />);

    const dialog = document.querySelector<HTMLDialogElement>('dialog')!;
    const cancelBtn = findControl(dialog, 'Cancel', 'footer button');
    const confirmBtn = findControl(dialog, /Delete/, 'footer button');

    confirmBtn.click();
    flushSync();
    expect(del).toHaveBeenCalledTimes(1);
    expect([cancelBtn.disabled, confirmBtn.disabled]).toEqual([true, true]);

    const cancelEvent = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(cancelEvent);
    expect(cancelEvent.defaultPrevented).toBe(true);
    cancelBtn.click();
    flushSync();
    expect(onclose).not.toHaveBeenCalled();

    finishDelete();
    await until(() => run.get() === null && !dialog.open && ondeleted.mock.calls.length === 1, 'delete done');
    expect(onclose).toHaveBeenCalled();
  });
});
