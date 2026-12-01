// @vitest-environment happy-dom
// Draft schema/storage, debounced persistence, initial query prefill, and name-independent server estimate keys.
import { createRoot, flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DRAFT_DEBOUNCE_MS, DRAFT_KEY, parseInitialQuery, parseQueryInt, readDraft, saveDraft, useDraftPersistence, type Draft } from './draft';
import { estimateKey, withServerCliName } from './estimate';
import { makeDraft, makeTrainConfig, memoryStorage, teardownRunNew } from './testHelpers';

afterEach(teardownRunNew);

const SERVER = 'http://127.0.0.1:7878';
const sampleDraft = makeDraft({
  server: SERVER,
  query: '',
  datasetId: 'ds_shapes',
  epochs: null,
  name: 'shapes-s-1',
});

describe('runnew/draft schema and storage', () => {
  it('reads back a saved draft and drops drafts from other servers or invalid JSON/storage', () => {
    const { storage } = memoryStorage();
    saveDraft(sampleDraft, () => storage);
    expect(readDraft(SERVER, () => storage)).toEqual(sampleDraft);

    for (const other of ['http://127.0.0.1:7979', 'mock']) {
      const s = memoryStorage().storage;
      saveDraft(sampleDraft, () => s);
      expect(readDraft(other, () => s)).toBeNull();
      expect(s.getItem(DRAFT_KEY)).toBeNull();
    }

    const bad = memoryStorage().storage;
    bad.setItem(DRAFT_KEY, '{');
    expect(readDraft(SERVER, () => bad)).toBeNull();
    expect(bad.getItem(DRAFT_KEY)).toBeNull();
    expect(
      readDraft(SERVER, () => {
        throw new Error('blocked');
      }),
    ).toBeNull();
  });

  it.each<[string, (d: Draft) => unknown]>([
    ['hsv null', (d) => ({ ...d, augment: { ...d.augment, hsv: null } })],
    ['hsv of two', (d) => ({ ...d, augment: { ...d.augment, hsv: [0.1, 0.2] } })],
    ['hsv of strings', (d) => ({ ...d, augment: { ...d.augment, hsv: ['0.1', 0.2, 0.3] } })],
    ['mosaic out of range', (d) => ({ ...d, augment: { ...d.augment, mosaic: 2 } })],
    ['scale of 1', (d) => ({ ...d, augment: { ...d.augment, scale: 1 } })],
    ['augment an array', (d) => ({ ...d, augment: [] })],
    ['an unknown size', (d) => ({ ...d, arch: 'folo-z' })],
    ['an unknown optimizer', (d) => ({ ...d, optimizer: 'adam' })],
    ['epochs as text', (d) => ({ ...d, epochs: '7' })],
    ['a missing flag', ({ amp: _, ...d }) => d],
    ['cloud without its target', (d) => ({ ...d, cloud: { ...d.cloud, target: 1 } })],
    ['not an object', () => [1, 2]],
    ['null', () => null],
    ['no server', ({ server: _, ...d }) => d],
  ])('drops a draft with %s and removes it', (_, change) => {
    const { storage } = memoryStorage();
    storage.setItem(DRAFT_KEY, JSON.stringify(change(sampleDraft)));
    expect(readDraft(SERVER, () => storage)).toBeNull();
    expect(storage.getItem(DRAFT_KEY)).toBeNull();
  });
});

describe('runnew/draft debounced persistence', () => {
  it('writes the initial ready draft immediately, then debounces rapid edits into one storage write', () => {
    vi.useFakeTimers();
    const mem = memoryStorage();
    const name = signal('initial');
    const ready = signal(false);
    const dispose = createRoot((d) => {
      useDraftPersistence({ ready: () => ready.get(), build: () => makeDraft({ name: name.get() }), store: () => mem.storage });
      return d;
    });
    flush();
    expect(mem.writes()).toBe(0);
    ready.set(true);
    flush();
    expect(mem.writes()).toBe(1);
    expect(JSON.parse(mem.read()!).name).toBe('initial');

    for (const v of ['a', 'ab', 'abc']) {
      name.set(v);
      flush();
    }
    expect(mem.writes()).toBe(1);
    vi.advanceTimersByTime(DRAFT_DEBOUNCE_MS - 1);
    expect(mem.writes()).toBe(1);
    vi.advanceTimersByTime(1);
    expect(mem.writes()).toBe(2);
    expect(JSON.parse(mem.read()!).name).toBe('abc');
    dispose();
  });

  it('flushes pending debounced edits on cleanup unless overwritten externally', () => {
    vi.useFakeTimers();
    const mem = memoryStorage();
    const epochs = signal(100);
    const dispose = createRoot((d) => {
      useDraftPersistence({ ready: () => true, build: () => makeDraft({ epochs: epochs.get() }), store: () => mem.storage });
      return d;
    });
    flush();
    epochs.set(42);
    flush();
    expect(mem.writes()).toBe(1);
    dispose();
    expect(mem.writes()).toBe(2);
    expect(JSON.parse(mem.read()!).epochs).toBe(42);

    const epochs2 = signal(50);
    const dispose2 = createRoot((d) => {
      useDraftPersistence({ ready: () => true, build: () => makeDraft({ epochs: epochs2.get() }), store: () => mem.storage });
      return d;
    });
    flush();
    epochs2.set(60);
    flush();
    mem.storage.setItem(DRAFT_KEY, '{"external":true}');
    dispose2();
    expect(mem.read()).toBe('{"external":true}');
  });

  it('markStarted cancels pending writes and never clears a newer form’s draft', () => {
    vi.useFakeTimers();
    const mem = memoryStorage();
    const name1 = signal('first');
    let ctrl1!: ReturnType<typeof useDraftPersistence>;
    const dispose1 = createRoot((d) => {
      ctrl1 = useDraftPersistence({ ready: () => true, build: () => makeDraft({ name: name1.get() }), store: () => mem.storage });
      return d;
    });
    flush();
    expect(mem.read()).not.toBeNull();

    const name2 = signal('second');
    const dispose2 = createRoot((d) => {
      useDraftPersistence({ ready: () => true, build: () => makeDraft({ name: name2.get() }), store: () => mem.storage });
      return d;
    });
    flush();
    name2.set('second-edited');
    flush();

    ctrl1.markStarted();
    vi.advanceTimersByTime(DRAFT_DEBOUNCE_MS);
    expect(JSON.parse(mem.read()!).name).toBe('second-edited');
    dispose1();
    dispose2();
  });
});

describe('runnew query prefill and serverEstimate name independence', () => {
  const linkDraft = makeDraft({ query: 'dataset=ds_a', datasetId: 'ds_a', arch: 'folo-m', epochs: 50, weights: 'm_old', name: 'old-name', nameEdited: true });

  it('parses ?weights=, ?dataset=, and ?imgsz= over another link’s draft, while letting an own draft win', () => {
    const q = new URLSearchParams('dataset=ds_b&imgsz=960&weights=m_fast_n');
    expect(parseInitialQuery(q, null, linkDraft)).toEqual({
      fromId: null,
      datasetId: 'ds_b',
      arch: 'folo-m',
      queryImgsz: true,
      imgsz: '960',
      imgszChosen: true,
      queryWeights: 'm_fast_n',
      weights: 'none',
    });
    expect(parseInitialQuery(q, linkDraft, linkDraft)).toEqual({
      fromId: null,
      datasetId: 'ds_a',
      arch: 'folo-m',
      queryImgsz: false,
      imgsz: '640',
      imgszChosen: false,
      queryWeights: null,
      weights: 'm_old',
    });
    expect(parseInitialQuery(new URLSearchParams('weights=none'), null, linkDraft)).toMatchObject({ queryWeights: null, weights: 'none' });
    expect(parseInitialQuery(new URLSearchParams('weights=   '), null, null).queryWeights).toBeNull();
  });

  it('validates integer query overrides against range and step', () => {
    const q = new URLSearchParams('epochs=40&bad=0&imgsz=960&odd=650&blank=');
    for (const [key, lo, hi, step, expected] of [
      ['epochs', 1, 10000, 1, '40'],
      ['bad', 1, 10000, 1, null],
      ['imgsz', 64, 4096, 32, '960'],
      ['odd', 64, 4096, 32, null],
      ['blank', 1, 100, 1, null],
    ] as const) {
      expect(parseQueryInt(q, key, lo, hi, step)).toBe(expected);
    }
  });

  it('omits run name from estimateKey and updates --name in server CLI commands without a roundtrip', () => {
    const cfg = makeTrainConfig();
    expect(estimateKey(cfg)).toBe(estimateKey({ ...cfg, name: 'completely-different-name' }));
    expect(estimateKey(cfg)).not.toBe(estimateKey({ ...cfg, epochs: 50 }));

    const base = 'folo train --data D:/x --weights D:/w.folo --name shapes-n';
    for (const [next, expected] of [
      ['shapes-n', base],
      ['custom-run', 'folo train --data D:/x --weights D:/w.folo --name custom-run'],
      ['my run', "folo train --data D:/x --weights D:/w.folo --name 'my run'"],
      ['-dash', 'folo train --data D:/x --weights D:/w.folo --name=-dash'],
      ['', 'folo train --data D:/x --weights D:/w.folo'],
    ] as const) {
      expect(withServerCliName(base, 'shapes-n', next)).toBe(expected);
    }
  });
});
