// @vitest-environment happy-dom
// Component tests for AddDatasetDialog (validation, registration, background generation, guards) and DatasetCard (mosaics, retry, revision/stats updates).
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Dataset } from '$lib/api/types';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import { button, clearToasts, click, deferred, makeStats, pressKey, q, qa, submitForm, typeInput, until, useDatasetDom } from '../dataset/testHelpers';
import AddDatasetDialog from './AddDatasetDialog';
import { pendingGeneration } from './changes';
import DatasetCard from './DatasetCard';
import type { ListedDataset } from './problem';

describe('AddDatasetDialog', () => {
  const env = useDatasetDom();
  const pathInput = () => q<HTMLInputElement>('input[id$="-path"]');
  const submitBtn = () => q<HTMLButtonElement>('button[type="submit"]');
  const describedText = (el: HTMLElement) => document.getElementById(el.getAttribute('aria-describedby')?.split(' ')[0] ?? '')?.textContent;

  async function register(path: string, known?: { id: string; name: string }[]) {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    go.mockClear();
    env.open(AddDatasetDialog, { open: true, known });
    typeInput(pathInput(), path);
    submitForm(pathInput().form!);
    await until(() => toast.items.length > 0 || q('.err'), 'registration response');
    return go;
  }

  it('describes all controls, gates/focuses invalid inputs, and handles folder registration edge cases', async () => {
    env.open(AddDatasetDialog, { open: true });
    expect(qa('.field').length).toBeGreaterThan(2);
    expect(undescribedFields(document)).toEqual([]);
    click(qa<HTMLButtonElement>('[role="tab"]').at(-1)!);
    expect(undescribedFields(document)).toEqual([]);

    env.open(AddDatasetDialog, { open: true, mode: 'folder' });
    expect(submitBtn().disabled).toBe(true);
    expect(describedText(submitBtn())).toBeTruthy();
    const p = typeInput(pathInput(), 'D:/data/my dataset');
    expect([submitBtn().disabled, submitBtn().hasAttribute('aria-describedby')]).toEqual([false, false]);
    const nameEl = q<HTMLInputElement>('input[id$="-name"]');
    typeInput(nameEl, 'my dataset!');
    submitBtn().focus();
    submitForm(p.form!);
    expect([submitBtn().disabled, !!describedText(submitBtn())]).toEqual([true, true]);
    expect(document.activeElement).toBe(nameEl);

    typeInput(pathInput(), 'relative/folder');
    submitBtn().focus();
    submitForm();
    expect(pathInput().getAttribute('aria-invalid')).toBe('true');
    expect(document.activeElement).toBe(pathInput());

    // Already-registered, quoted path, unlabeled folder, and non-trainable split.
    let go = await register('D:\\data\\shapes\\', [{ id: 'ds_fasteners', name: 'fasteners' }, { id: 'ds_shapes', name: 'shapes' }]);
    expect(toast.items[0]).toMatchObject({ tone: 'info', title: 'Already registered as shapes' });
    expect(go).toHaveBeenCalledWith('/datasets/ds_shapes');

    clearToasts();
    go = await register('D:/data/shapes-hard');
    expect(toast.items[0]?.title).toBe('Already registered as shapes-hard');
    expect(go).toHaveBeenCalledWith('/datasets/ds_shapes_hard');

    env.open(AddDatasetDialog, { open: true });
    typeInput(pathInput(), '"D:\\data\\shapes"');
    expect(q<HTMLInputElement>('input[id$="-name"]').placeholder).toBe('shapes');
    clearToasts();
    go = await register(' "D:\\data\\shapes" ', [{ id: 'ds_fasteners', name: 'fasteners' }]);
    expect(go).toHaveBeenCalledWith('/datasets/ds_shapes');
    expect(toast.items[0]).toMatchObject({ tone: 'success', title: 'Dataset registered' });

    env.resetSubcase();
    const create = vi.spyOn(env.api, 'createDataset');
    create.mockRejectedValueOnce(new ApiError(400, 'unknown_format', "'D:/data/images-only' has 2 images but no labels", 'label them first'));
    await register('D:/data/images-only', []);
    expect(q('.err').textContent).toContain('Label them first: an agent can draw the boxes in Label images.');
    expect(q('.err a')?.getAttribute('href')).toBe('#/datasets/label');

    clearToasts();
    const ds = await env.api.dataset('ds_shapes');
    create.mockResolvedValueOnce({ ...ds, id: 'ds_new', name: 'bccd', splits: { train: 0, val: 0, test: 72 } });
    await register('D:/data/bccd/annotations/instances_test.json', [{ id: 'ds_shapes', name: 'shapes' }]);
    expect(toast.items[0]).toMatchObject({ title: 'Dataset registered', detail: 'bccd · all 72 images are in the test split, none to train on' });
  });

  it('persists pending folder reads, defers errors while unloading, and routes background synthetic completions', async () => {
    const read = env.api.createDataset.bind(env.api);
    const gate = deferred<Dataset>();
    vi.spyOn(env.api, 'createDataset').mockImplementation((b) => gate.promise.then(() => read(b)));
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(AddDatasetDialog, { open: true, known: [] });
    typeInput(pathInput(), 'D:\\data\\shapes');
    submitForm();
    await until(() => pendingGeneration(hub.server), 'pending generation');
    expect(pendingGeneration(hub.server)).toMatchObject({ name: 'shapes', path: 'D:\\data\\shapes', what: 'Reading shapes' });
    gate.resolve({} as Dataset);
    await vi.waitFor(() => expect(pendingGeneration(hub.server)).toBeNull());

    const failGate = deferred<Dataset>();
    vi.spyOn(env.api, 'createDataset').mockImplementation(() => failGate.promise);
    env.open(AddDatasetDialog, { open: true, known: [] });
    typeInput(pathInput(), 'D:/data/coco');
    submitForm();
    await until(() => pendingGeneration(hub.server), 'pending coco');
    try {
      window.dispatchEvent(new Event('beforeunload'));
      failGate.reject(new ApiError(0, 'network', 'Cannot reach the FOLO server.'));
      await new Promise((r) => setTimeout(r));
      expect(pendingGeneration(hub.server)).toMatchObject({ path: 'D:/data/coco', what: 'Reading coco' });
      expect(q('.err')).toBeNull();
    } finally { window.dispatchEvent(new Event('pageshow')); }
    flushSync();
    expect(q('.err')?.textContent).toContain("Can't reach the FOLO server");
    expect(pendingGeneration(hub.server)).toBeNull();

    // Background synthetic generation: dismissed -> toast; reopened -> dialog status; unmounted -> toast.
    env.resetSubcase();
    const ds = await env.api.dataset('ds_shapes');
    const go2 = vi.spyOn(router, 'go').mockImplementation(() => {});
    const g1 = deferred<Dataset>();
    vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g1.promise);
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    submitForm();
    expect([q<HTMLFieldSetElement>('fieldset').disabled, q('p[role="status"]')?.textContent?.includes('Generating 1,000 images…')]).toEqual([true, true]);
    click(button('Close')!);
    expect(toast.items.at(-1)).toMatchObject({ tone: 'info', title: 'Still generating 1,000 images' });
    g1.resolve(ds);
    await vi.waitFor(() => expect(toast.items.at(-1)?.title).toBe('Synthetic dataset ready'));
    expect(go2).not.toHaveBeenCalled();
    toast.items.at(-1)!.action!.run();
    expect(go2).toHaveBeenCalledWith('/datasets/ds_shapes');

    go2.mockClear();
    const g2 = deferred<Dataset>();
    vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g2.promise);
    const open = signal(true);
    env.mount(() => <AddDatasetDialog bind:open={open} mode="synthetic" />);
    submitForm(); open.set(false); flushSync(); open.set(true); flushSync();
    const before = toast.items.length;
    g2.resolve(ds);
    await until(() => q('dialog')?.textContent?.includes('Synthetic dataset ready'), 'dialog status');
    expect([open.peek(), go2.mock.calls.length, toast.items.length]).toEqual([true, 0, before]);

    for (const ok of [true, false]) {
      const g = deferred<Dataset>();
      vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
      submitForm(); env.unmount();
      if (ok) g.resolve(ds); else g.reject(new ApiError(500, 'internal', 'disk full'));
      await vi.waitFor(() => expect(toast.items.at(-1)).toMatchObject(ok ? { title: 'Synthetic dataset ready' } : { tone: 'error' }));
      expect(go2).not.toHaveBeenCalled();
    }
    void go;
  });

  it('validates synthetic bounds/focus/class cap/deduplication and guards epoch/connecting transitions', async () => {
    vi.spyOn(router, 'go').mockImplementation(() => {});
    const create = vi.spyOn(env.api, 'createSyntheticDataset');
    for (const { label, bad, msg, good, key, want, attrs } of [
      { label: 'Seed', bad: ['9007199254740993', '9007199254740990.5', '1e3'], msg: 'A whole number from 0 to 9,007,199,254,740,991.', good: '4294967296', key: 'seed' as const, want: 4294967296 },
      { label: 'Images', bad: ['10.5', '0', '100001'], msg: 'A whole number from 1 to 100,000.', good: '1', key: 'images' as const, want: 1, attrs: ['1', '100000', '1'] },
    ]) {
      create.mockClear();
      env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
      const field = qa('.field').find((f) => f.querySelector('label')?.textContent === label)!;
      const input = q<HTMLInputElement>('input', field);
      if (attrs) expect([input.min, input.max, input.step]).toEqual(attrs);
      for (const v of bad) { typeInput(input, v); submitForm(); expect(q('.msg.error', field)?.textContent).toBe(msg); }
      expect(create).not.toHaveBeenCalled();
      typeInput(input, good); submitForm();
      await vi.waitFor(() => expect(create).toHaveBeenCalledOnce());
      expect(create.mock.calls[0]![0][key]).toBe(want);
    }

    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    const imagesEl = q<HTMLInputElement>('input[id$="-images"]'), seedEl = q<HTMLInputElement>('input[id$="-seed"]');
    typeInput(imagesEl, '10.5'); typeInput(seedEl, 'abc'); submitBtn().focus(); submitForm();
    expect(document.activeElement).toBe(imagesEl);
    typeInput(imagesEl, '10'); submitBtn().focus(); submitForm();
    expect(document.activeElement).toBe(seedEl);

    const clsInput = q<HTMLInputElement>('input[id$="-classes"]');
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, car, dog');
    pressKey(clsInput, 'Enter');
    expect(qa('.chip')).toHaveLength(8);
    expect(describedText(clsInput)).toContain('8 of 8');

    create.mockClear();
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic', known: [{ id: 'ds_a', name: 'shapes-synth' }, { id: 'ds_b', name: 'bccd' }] });
    const sname = q<HTMLInputElement>('input[id$="-sname"]');
    expect(sname.placeholder).toBe('shapes-synth-2');
    typeInput(sname, 'BCCD');
    expect(describedText(sname)).toBe('A dataset is already called BCCD. Another name tells them apart.');
    typeInput(sname, ''); submitForm();
    await vi.waitFor(() => expect(create).toHaveBeenCalled());
    expect(create.mock.calls[0]![0].name).toBe('shapes-synth-2');

    // Epoch and connecting guards
    env.resetSubcase();
    const sample = (await env.api.datasets())[0]!;
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock';
      const g = deferred<Dataset>();
      vi.spyOn(env.api, 'createDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] });
      typeInput(pathInput(), 'D:/data/shapes'); submitForm();
      interrupt(); g.resolve({ ...sample, id: 'ds_stale' });
      await Promise.resolve(); await Promise.resolve(); flushSync();
      expect([go.mock.calls.length, toast.items.length]).toEqual([0, 0]);
    }
    const createReg = vi.spyOn(env.api, 'createDataset');
    createReg.mockClear();
    hub.mode = 'connecting';
    env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] });
    typeInput(pathInput(), 'D:/data/shapes');
    expect(submitBtn().disabled).toBe(true);
    submitForm(); await Promise.resolve();
    expect(createReg).not.toHaveBeenCalled();

    const preflight = deferred<Dataset[]>();
    vi.spyOn(env.api, 'datasets').mockImplementationOnce(() => preflight.promise);
    hub.mode = 'mock';
    env.open(AddDatasetDialog, { open: true, mode: 'folder' });
    typeInput(pathInput(), 'D:/data/shapes'); submitForm();
    hub.mode = 'connecting'; preflight.resolve([]);
    await Promise.resolve(); await Promise.resolve();
    expect(createReg).not.toHaveBeenCalled();
  });
});

describe('DatasetCard', () => {
  const env = useDatasetDom();

  async function mountCard(initial: (first: ListedDataset) => ListedDataset) {
    vi.stubGlobal('IntersectionObserver', undefined);
    const [first] = await env.api.datasets();
    const asked = vi.spyOn(env.api, 'datasetImages');
    const ds = signal<ListedDataset>(initial(first!));
    env.mount(() => <DatasetCard dataset={ds.get()} />);
    return { first: first!, ds, asked };
  }

  it('reloads mosaics on recovery/changes/retry/revision/stats and skips redundant progressive stats fetches', async () => {
    const { first, ds, asked } = await mountCard((f) => ({ ...f, problem: 'missing' }));
    expect(asked).not.toHaveBeenCalled();
    expect(q('.mosaic .none', env.target)).not.toBeNull();
    ds.set({ ...first }); flushSync();
    expect(asked).toHaveBeenCalledTimes(1);
    await until(() => q('.mosaic .dsimg', env.target), 'mosaic');
    expect(q('.mosaic .none', env.target)).toBeNull();
    ds.set({ ...first }); flushSync();
    expect(asked).toHaveBeenCalledTimes(1);
    ds.set({ ...first, splits: { ...first.splits, train: first.splits.train + 8 } }); flushSync();
    expect(asked).toHaveBeenCalledTimes(2);

    // Retry on error + auto-recovery on next refresh
    env.resetSubcase();
    const real = env.api.datasetImages.bind(env.api);
    let down = true;
    vi.spyOn(env.api, 'datasetImages').mockImplementation((...a) => (down ? Promise.reject(new Error('offline')) : real(...a)));
    const r = await mountCard((f) => ({ ...f }));
    const retry = await until(() => q<HTMLButtonElement>('.mosaic .none button', env.target), 'Retry button');
    expect(retry.getAttribute('aria-label')).toBe(`Retry the images of ${r.first.name}`);
    click(retry);
    expect(r.asked).toHaveBeenCalledTimes(2);
    await until(() => q('.mosaic .none button', env.target), 'still failed');
    down = false; r.ds.set({ ...r.first }); flushSync();
    expect(r.asked).toHaveBeenCalledTimes(3);
    await until(() => q('.mosaic .dsimg', env.target), 'recovered mosaic');

    // Progressive stats arrive without refetch; later box-count/revision/class_counts changes reload & bust URLs.
    env.resetSubcase();
    const [f0] = await env.api.datasets();
    const detail = await env.api.dataset(f0!.id);
    const p = await mountCard((f) => ({ ...f, stats: undefined, pending: true }));
    expect(p.asked).toHaveBeenCalledTimes(1);
    p.ds.set({ ...detail }); flushSync();
    expect(p.asked).toHaveBeenCalledTimes(1);
    p.ds.set({ ...detail, stats: { ...detail.stats!, boxes: detail.stats!.boxes + 3 } }); flushSync();
    expect(p.asked).toHaveBeenCalledTimes(2);

    env.resetSubcase();
    vi.spyOn(env.api, 'imageUrl').mockImplementation(async (dsId, imgId, thumb) => `/api/datasets/${dsId}/images/${imgId}${thumb ? `?thumb=${thumb}` : ''}`);
    const rev = await mountCard((f) => ({ ...f, revision: 'rev-a' }));
    await until(() => q<HTMLImageElement>('.mosaic .dsimg img', env.target)?.getAttribute('src'), 'initial mosaic');
    expect(q<HTMLImageElement>('.mosaic .dsimg img', env.target).getAttribute('src')).not.toContain('rev=');
    rev.ds.set({ ...rev.first, revision: 'rev-b' }); flushSync();
    await until(() => q<HTMLImageElement>('.mosaic .dsimg img', env.target)?.getAttribute('src')?.includes('rev=1'), 'rev=1');
    const withStats: ListedDataset = { ...rev.first, revision: undefined, stats: makeStats({ boxes: 10, class_counts: [5, 5], box_size_hist: { edges: [0, 1], counts: [10] }, boxes_per_image_hist: { edges: [0, 5], counts: [4] } }) };
    rev.ds.set(withStats); flushSync();
    const beforeSwap = rev.asked.mock.calls.length;
    rev.ds.set({ ...withStats, stats: { ...withStats.stats!, class_counts: [4, 6] } }); flushSync();
    expect(rev.asked).toHaveBeenCalledTimes(beforeSwap + 1);
  });
});
