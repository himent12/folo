// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import type { Dataset } from '$lib/api/types';
import { router } from '$lib/router';
import { undescribedFields } from '$lib/ui/fieldA11y';
import { toast } from '$lib/ui/toast';
import { button, clearToasts, click, deferred, pressKey, q, qa, submitForm, typeInput, until, useDatasetDom } from '../dataset/testHelpers';
import AddDatasetDialog from './AddDatasetDialog';
import { pendingGeneration } from './changes';

describe('AddDatasetDialog', () => {
  const env = useDatasetDom();
  const pathInput = () => q<HTMLInputElement>('input[id$="-path"]');
  const submitBtn = () => q<HTMLButtonElement>('button[type="submit"]');
  const describedText = (el: HTMLElement) => document.getElementById(el.getAttribute('aria-describedby')?.split(' ')[0] ?? '')?.textContent;

  async function register(path: string, known?: { id: string; name: string }[]) {
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    env.open(AddDatasetDialog, { open: true, known });
    typeInput(pathInput(), path);
    submitForm(pathInput().form!);
    await until(() => toast.items.length > 0 || q('.err'), 'registration response');
    return go;
  }

  it('describes every control by hint or error in both modes and gates Register on missing/invalid inputs', () => {
    env.open(AddDatasetDialog, { open: true });
    expect(qa('.field').length).toBeGreaterThan(2);
    expect(undescribedFields(document)).toEqual([]);
    click(qa<HTMLButtonElement>('[role="tab"]').at(-1)!);
    expect(undescribedFields(document)).toEqual([]);

    env.open(AddDatasetDialog, { open: true });
    expect(submitBtn().disabled).toBe(true);
    expect(describedText(submitBtn())).toBeTruthy();
    const p = typeInput(pathInput(), 'D:/data/my dataset');
    expect(submitBtn().disabled).toBe(false);
    expect(submitBtn().hasAttribute('aria-describedby')).toBe(false);
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'my dataset!');
    submitForm(p.form!);
    expect(submitBtn().disabled).toBe(true);
    expect(describedText(submitBtn())).toBeTruthy();
    typeInput(q<HTMLInputElement>('input[id$="-name"]'), 'my-dataset');
    expect(submitBtn().disabled).toBe(false);
  });

  it('detects already-registered folders, reads list when omitted, handles quoted paths, and announces new datasets', async () => {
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
  });

  it('persists pending folder reads across reload and defers failure reporting while leaving until pageshow', async () => {
    const read = env.api.createDataset.bind(env.api);
    const gate = deferred<Dataset>();
    vi.spyOn(env.api, 'createDataset').mockImplementation((b) => gate.promise.then(() => read(b)));
    vi.spyOn(router, 'go').mockImplementation(() => {});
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
    } finally {
      window.dispatchEvent(new Event('pageshow'));
    }
    flushSync();
    expect(q('.err')?.textContent).toContain("Can't reach the FOLO server");
    expect(pendingGeneration(hub.server)).toBeNull();
  });

  it('rejects relative paths, points unlabeled folders to Label images, and notes non-trainable splits', async () => {
    const create = vi.spyOn(env.api, 'createDataset');
    env.open(AddDatasetDialog, { open: true });
    typeInput(pathInput(), 'bccd');
    submitForm();
    expect(q('.msg.error')?.textContent).toContain('Use the full path, such as D:/data/my-dataset.');
    expect(create).not.toHaveBeenCalled();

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

  it('locks form during generation and routes completion to toast or reopened dialog status without jumping', async () => {
    const ds = await env.api.dataset('ds_shapes');
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});

    // Dismissed while running -> toast with Open action.
    const g1 = deferred<Dataset>();
    vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g1.promise);
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    submitForm();
    expect(q<HTMLFieldSetElement>('fieldset').disabled).toBe(true);
    expect(q('p[role="status"]')?.textContent).toContain('Generating 1,000 images…');
    click(button('Close')!);
    expect(toast.items.at(-1)).toMatchObject({ tone: 'info', title: 'Still generating 1,000 images' });
    g1.resolve(ds);
    await vi.waitFor(() => expect(toast.items.at(-1)?.title).toBe('Synthetic dataset ready'));
    expect(go).not.toHaveBeenCalled();
    toast.items.at(-1)!.action!.run();
    expect(go).toHaveBeenCalledWith('/datasets/ds_shapes');

    // Closed and reopened before completion -> dialog status, no navigation, no new toast.
    go.mockClear();
    const g2 = deferred<Dataset>();
    vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g2.promise);
    const open = signal(true);
    env.mount(() => <AddDatasetDialog bind:open={open} mode="synthetic" />);
    submitForm();
    open.set(false);
    flushSync();
    open.set(true);
    flushSync();
    const before = toast.items.length;
    g2.resolve(ds);
    await until(() => q('dialog')?.textContent?.includes('Synthetic dataset ready'), 'dialog status');
    expect([open.peek(), go.mock.calls.length, toast.items.length]).toEqual([true, 0, before]);

    // Unmounted mid-request -> toast for both success and error.
    for (const ok of [true, false]) {
      const g = deferred<Dataset>();
      vi.spyOn(env.api, 'createSyntheticDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
      submitForm();
      env.unmount();
      if (ok) g.resolve(ds);
      else g.reject(new ApiError(500, 'internal', 'disk full'));
      await vi.waitFor(() => expect(toast.items.at(-1)).toMatchObject(ok ? { title: 'Synthetic dataset ready' } : { tone: 'error' }));
      expect(go).not.toHaveBeenCalled();
    }
  });

  it('validates synthetic seed/image bounds, caps classes at 8, and deduplicates default names', async () => {
    vi.spyOn(router, 'go').mockImplementation(() => {});
    const create = vi.spyOn(env.api, 'createSyntheticDataset');

    // Seed bounds & Images bounds
    for (const { label, bad, msg, good, key, want, attrs } of [
      { label: 'Seed', bad: ['9007199254740993', '9007199254740990.5', '1e3'], msg: 'A whole number from 0 to 9,007,199,254,740,991.', good: '4294967296', key: 'seed' as const, want: 4294967296 },
      { label: 'Images', bad: ['10.5', '0', '100001'], msg: 'A whole number from 1 to 100,000.', good: '1', key: 'images' as const, want: 1, attrs: ['1', '100000', '1'] },
    ]) {
      create.mockClear();
      env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
      const field = qa('.field').find((f) => f.querySelector('label')?.textContent === label)!;
      const input = q<HTMLInputElement>('input', field);
      if (attrs) expect([input.min, input.max, input.step]).toEqual(attrs);
      for (const v of bad) {
        typeInput(input, v);
        submitForm();
        expect(q('.msg.error', field)?.textContent).toBe(msg);
      }
      expect(create).not.toHaveBeenCalled();
      typeInput(input, good);
      submitForm();
      await vi.waitFor(() => expect(create).toHaveBeenCalledOnce());
      expect(create.mock.calls[0]![0][key]).toBe(want);
    }

    // Class cap (8 shapes)
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    const clsInput = q<HTMLInputElement>('input[id$="-classes"]');
    typeInput(clsInput, 'star, ring, cross, hexagon, heart, car, dog');
    pressKey(clsInput, 'Enter');
    expect(qa('.chip')).toHaveLength(8);
    expect(describedText(clsInput)).toContain('8 of 8');

    // Taken name hint & numbered default
    create.mockClear();
    env.open(AddDatasetDialog, { open: true, mode: 'synthetic', known: [{ id: 'ds_a', name: 'shapes-synth' }, { id: 'ds_b', name: 'bccd' }] });
    const sname = q<HTMLInputElement>('input[id$="-sname"]');
    expect(sname.placeholder).toBe('shapes-synth-2');
    typeInput(sname, 'BCCD');
    expect(describedText(sname)).toBe('A dataset is already called BCCD. Another name tells them apart.');
    typeInput(sname, '');
    submitForm();
    await vi.waitFor(() => expect(create).toHaveBeenCalled());
    expect(create.mock.calls[0]![0].name).toBe('shapes-synth-2');
  });

  it('focuses the first invalid field on failed validation in both folder and synthetic modes', () => {
    env.open(AddDatasetDialog, { open: true, mode: 'folder' });
    const nameEl = q<HTMLInputElement>('input[id$="-name"]');
    typeInput(pathInput(), 'relative/folder');
    submitBtn().focus();
    submitForm();
    expect([submitBtn().disabled, pathInput().getAttribute('aria-invalid'), document.activeElement === pathInput()]).toEqual([true, 'true', true]);

    typeInput(pathInput(), 'D:/data/valid');
    typeInput(nameEl, 'bad name!');
    submitBtn().focus();
    submitForm();
    expect(document.activeElement).toBe(nameEl);

    env.open(AddDatasetDialog, { open: true, mode: 'synthetic' });
    const imagesEl = q<HTMLInputElement>('input[id$="-images"]');
    const seedEl = q<HTMLInputElement>('input[id$="-seed"]');
    typeInput(imagesEl, '10.5');
    typeInput(seedEl, 'abc');
    submitBtn().focus();
    submitForm();
    expect(document.activeElement).toBe(imagesEl);
    typeInput(imagesEl, '10');
    submitBtn().focus();
    submitForm();
    expect(document.activeElement).toBe(seedEl);
  });

  it('ignores completions after server epoch/connecting transitions and blocks registration while connecting', async () => {
    const sample = (await env.api.datasets())[0]!;
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});

    for (const interrupt of [() => hub.epoch++, () => (hub.mode = 'connecting')]) {
      hub.mode = 'mock';
      const g = deferred<Dataset>();
      vi.spyOn(env.api, 'createDataset').mockImplementationOnce(() => g.promise);
      env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] });
      typeInput(pathInput(), 'D:/data/shapes');
      submitForm();
      interrupt();
      g.resolve({ ...sample, id: 'ds_stale' });
      await Promise.resolve();
      await Promise.resolve();
      flushSync();
      expect(go).not.toHaveBeenCalled();
      expect(toast.items).toEqual([]);
    }

    // Blocked while already connecting, and when transitioning to connecting during preflight datasets().
    const create = vi.spyOn(env.api, 'createDataset');
    create.mockClear();
    hub.mode = 'connecting';
    env.open(AddDatasetDialog, { open: true, mode: 'folder', known: [] });
    typeInput(pathInput(), 'D:/data/shapes');
    expect(submitBtn().disabled).toBe(true);
    submitForm();
    await Promise.resolve();
    expect(create).not.toHaveBeenCalled();

    const preflight = deferred<Dataset[]>();
    vi.spyOn(env.api, 'datasets').mockImplementationOnce(() => preflight.promise);
    hub.mode = 'mock';
    env.open(AddDatasetDialog, { open: true, mode: 'folder' });
    typeInput(pathInput(), 'D:/data/shapes');
    submitForm();
    hub.mode = 'connecting';
    preflight.resolve([]);
    await Promise.resolve();
    await Promise.resolve();
    expect(create).not.toHaveBeenCalled();
  });
});
