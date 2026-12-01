// @vitest-environment happy-dom
// Validation sample inspector: file name lookup caching, Previous/Next + arrow keys, and Samples rewind bounds.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import Samples, { imageFileName, SampleInspector } from './Samples';
import { createDomEnv, findControl, until } from './testHelpers';

const env = createDomEnv();
beforeEach(() => env.setup({ mock: true }));
afterEach(() => env.teardown());

describe('SampleInspector & imageFileName', () => {
  it('names the image by its file, steps by button and arrow key, and suppresses arrows under a top modal', async () => {
    const api = hub.api as MockApi;
    const done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const { samples, epoch } = await api.runSamples(done.id);
    const files = await Promise.all(
      samples.slice(0, 2).map(async (s) => (await api.datasetImages('ds_shapes', { offset: Number(s.image_id.replace(/^\D+/, '')), limit: 1 })).images[0]!.file.split('/').pop()),
    );
    const index = signal<number | null>(0);
    env.mount(() => (
      <SampleInspector samples={samples} index={index.get()} onindex={(i) => index.set(i)} epoch={epoch} classes={['circle', 'square', 'triangle']} preds={(s) => s.pred} truth={(s) => s.truth} describe={() => ''} />
    ));

    const title = () => document.querySelector('dialog h2')?.textContent;
    await until(() => title() === `${files[0]} · epoch ${epoch}`, 'first file title');
    expect(findControl(document, 'Previous', 'dialog footer button').disabled).toBe(true);
    findControl(document, 'Next', 'dialog footer button').click();
    flushSync();
    expect(index.get()).toBe(1);
    await until(() => title() === `${files[1]} · epoch ${epoch}`, 'second file title');

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    flushSync();
    expect(index.get()).toBe(0);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    expect(index.get()).toBe(0);
    expect(document.querySelector('dialog footer .pos')!.getAttribute('aria-live')).toBe('polite');

    const topDialog = document.createElement('dialog');
    topDialog.open = true;
    document.body.appendChild(topDialog);
    try {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
      flushSync();
      expect(index.get()).toBe(0);
    } finally {
      topDialog.remove();
    }
  });

  it('caches imageFileName per API instance and skips non-numeric image ids', async () => {
    const a = new MockApi('normal', 0);
    const b = new MockApi('normal', 0);
    const ask = (api: MockApi, file: string) => vi.spyOn(api, 'datasetImages').mockResolvedValue({ total: 1, images: [{ id: 'img_3', file, split: 'val', width: 64, height: 64, boxes: [] }] });
    const fromA = ask(a, 'D:/a/one.jpg');
    const fromB = ask(b, 'E:/b/other.jpg');
    hub.api = a;
    expect(await imageFileName('ds_x', 'img_3')).toBe('one.jpg');
    expect(await imageFileName('ds_x', 'img_3')).toBe('one.jpg');
    hub.api = b;
    expect(await imageFileName('ds_x', 'img_3')).toBe('other.jpg');
    expect([fromA.mock.calls.length, fromB.mock.calls.length]).toEqual([1, 1]);

    const c = new MockApi('normal', 0);
    const spy = vi.spyOn(c, 'datasetImages');
    hub.api = c;
    expect(await imageFileName('ds_x', 'no_digits')).toBeNull();
    expect(spy).not.toHaveBeenCalled();
  });

  it('resets picked epoch past epochsDone back to latest and closes inspector when samples shrink or clear', async () => {
    const done = (await hub.api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const full = await hub.api.runSamples(done.id, 10);
    const spy = vi.spyOn(hub.api, 'runSamples').mockImplementation(async (_id, ep) => ({ epoch: ep ?? 1, samples: ep === 5 ? full.samples.slice(0, 1) : full.samples.slice(0, 4) }));
    vi.spyOn(hub.api, 'imageUrl').mockResolvedValue('data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7');
    const epochsDone = signal(10);
    env.mount(() => <Samples runId={done.id} classes={['circle', 'square', 'triangle']} epochsDone={epochsDone.get()} />);
    await until(() => env.target.querySelectorAll('.cell').length === 4, '4 samples');

    const sel = env.target.querySelector<HTMLSelectElement>('select[aria-label="Epoch"]')!;
    sel.value = '10';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    await until(() => spy.mock.calls.some((c) => c[1] === 10) && env.target.querySelectorAll('.cell').length === 4, 'epoch 10');

    env.target.querySelectorAll<HTMLButtonElement>('.cell')[2]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector open');

    spy.mockClear();
    epochsDone.set(5);
    await until(() => sel.value === 'latest' && env.target.querySelectorAll('.cell').length === 1 && !document.querySelector('dialog[open]'), 'rewind to 5');
    expect(spy.mock.calls.map((c) => c[1])).toEqual([5]);

    env.target.querySelectorAll<HTMLButtonElement>('.cell')[0]!.click();
    await until(() => document.querySelector<HTMLDialogElement>('dialog[open]'), 'inspector reopen');
    epochsDone.set(0);
    await until(() => !document.querySelector('dialog[open]'), 'inspector closed on 0 epochs');
  });
});
