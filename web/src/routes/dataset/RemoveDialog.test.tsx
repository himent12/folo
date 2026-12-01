// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Run } from '$lib/api/types';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import RemoveDialog, { runsImpact, writtenByServer } from './RemoveDialog';
import { button, clearToasts, click, deferred, q, until, useDatasetDom } from './testHelpers';

const mockRun = (name: string, status: Run['status'], dataset_id: string) => ({ name, status, config: { dataset_id } }) as Run;

describe('runsImpact & writtenByServer', () => {
  it('summarizes run impact and detects server-generated dataset folders', () => {
    expect(runsImpact([])).toBeNull();
    expect(runsImpact([{ name: 'a', status: 'completed' }])).toEqual({
      lost: '1 run trained on it. It keeps its metrics and models, but its sample images will not show until the folder is registered again.',
      active: null,
    });
    const two = runsImpact([{ name: 'a', status: 'completed' }, { name: 'cells-s', status: 'running' }])!;
    expect(two.lost).toMatch(/^2 runs trained on it\. They keep their metrics and models, but their sample images/);
    expect(two.active).toBe('cells-s is training or queued on it now: it carries on.');
    expect(runsImpact([{ name: 'a', status: 'queued' }, { name: 'b', status: 'running' }])!.active).toBe('2 runs are training or queued on it now: they carry on.');

    for (const [p, dir, want] of [
      ['D:/folo/datasets/shapes-synth', 'D:/folo', true],
      ['d:\\FOLO\\datasets\\shapes-synth\\', 'D:/folo/', true],
      ['/home/me/.folo/datasets/x', '/home/me/.folo', true],
      ['D:/folo/datasets', 'D:/folo', false],
      ['D:/data/shapes', 'D:/folo', false],
      ['D:/folo-other/datasets/x', 'D:/folo', false],
      ['D:/folo/datasets/x', undefined, false],
    ] as const) {
      expect(writtenByServer(p, dir)).toBe(want);
    }
  });
});

describe('RemoveDialog', () => {
  const env = useDatasetDom();
  const synthDs = { id: 'ds_x', name: 'shapes-synth', path: 'D:/folo/datasets/shapes-synth', splits: { train: 800, val: 200, test: 0 } };
  const userDs = { id: 'ds_x', name: 'cells', path: 'D:/data/cells' };

  it('shows run impact and controls optional file deletion for server-generated datasets', async () => {
    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('a', 'completed', 'ds_x'), mockRun('b', 'running', 'ds_x'), mockRun('c', 'completed', 'ds_other')]);
    env.open(RemoveDialog, { open: true, dataset: userDs });
    await until(() => q('dialog')?.textContent?.includes('2 runs trained on it.'), 'run impact');
    expect(q('dialog').textContent).toContain('b is training or queued on it now: it carries on.');
    expect(q('dialog').textContent).not.toContain('keep their results');
    expect(q('dialog .switch')).toBeNull();

    const sys = await env.api.system();
    vi.spyOn(env.api, 'system').mockResolvedValue({ ...sys, data_dir: 'D:/folo' });
    vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const del = vi.spyOn(env.api, 'deleteDataset').mockResolvedValue();
    env.open(RemoveDialog, { open: true, dataset: synthDs });
    const box = await until(() => q<HTMLInputElement>('dialog .switch input'), 'delete files switch');
    expect(q('dialog .switch').textContent).toContain('Also delete the 1,000 generated images');
    click(box);
    click(button('Remove and delete files', q('dialog'))!);
    await vi.waitFor(() => expect(del).toHaveBeenCalledWith('ds_x', { files: true }));

    // Active run on another dataset blocks file deletion with an explanation.
    vi.spyOn(env.api, 'runs').mockResolvedValue([mockRun('elsewhere', 'queued', 'ds_other')]);
    env.open(RemoveDialog, { open: true, dataset: synthDs });
    await until(() => q('dialog')?.textContent?.includes('Its 1,000 generated images can be deleted too once no run is queued or training.'), 'busy note');
    expect([q('dialog .switch'), q('dialog').textContent?.includes('trained on it')]).toEqual([null, false]);
  });

  it('locks dismissal in flight and guards navigation, unmount, epoch/connecting transitions', async () => {
    vi.spyOn(env.api, 'runs').mockResolvedValue([]);
    const g1 = deferred();
    const del = vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g1.promise);
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(RemoveDialog, { open: true, dataset: userDs });

    const dialog = q<HTMLDialogElement>('dialog');
    const cancelBtn = button('Cancel', q('footer', dialog))!;
    click(button(/Remove/, q('footer', dialog))!);
    expect([del.mock.calls.length, cancelBtn.disabled]).toEqual([1, true]);
    const ev = new Event('cancel', { cancelable: true });
    dialog.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);
    env.unmount();
    g1.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(go).not.toHaveBeenCalled();

    // Skips redirect when navigation to another route is already underway while mounted.
    go.mockRestore();
    router.go('/datasets/ds_x', { replace: true });
    const releaseHold = router.holdWhile((to) => to.path === '/runs');
    env.onCleanup(releaseHold);
    const g2 = deferred();
    vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g2.promise);
    env.open(RemoveDialog, { open: true, dataset: userDs });
    click(button(/Remove/, q('dialog footer'))!);
    router.go('/runs');
    expect([router.location.path, router.route.path]).toEqual(['/runs', '/datasets/ds_x']);
    const goSpy = vi.spyOn(router, 'go');
    g2.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect([goSpy.mock.calls.length, router.location.path]).toEqual([0, '/runs']);
    releaseHold();

    // Ignores completion on server epoch or hub.mode='connecting' change, and blocks while connecting.
    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock';
      goSpy.mockClear();
      clearToasts();
      const g = deferred();
      vi.spyOn(env.api, 'deleteDataset').mockImplementationOnce(() => g.promise);
      env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_ep' } });
      click(button(/Remove/, q('dialog footer'))!);
      interrupt();
      g.resolve();
      await Promise.resolve();
      await Promise.resolve();
      expect([goSpy.mock.calls.length, toast.items.length]).toEqual([0, 0]);
    }

    del.mockClear();
    hub.mode = 'connecting';
    env.open(RemoveDialog, { open: true, dataset: { ...userDs, id: 'ds_conn' } });
    const btn = button(/Remove/, q('dialog footer'))!;
    expect(btn.disabled).toBe(true);
    click(btn);
    await Promise.resolve();
    expect(del).not.toHaveBeenCalled();
  });
});
