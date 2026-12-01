// @vitest-environment happy-dom
// Consolidated unit tests for Playground helpers in predict.ts, session.ts, json.ts, useModelCatalog.ts, and viewState.ts.
import { createRoot, flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hub } from '$lib/api/index';
import type { Dataset, DatasetImage, Model } from '$lib/api/types';
import { toast } from '$lib/ui/toast';
import { jsonLines, jsonText, jsonTokens } from './json';
import { buildWasmDetectOptions, hasFoloQuantMetadata, looksLikeFolo } from './predict';
import { fromUrl, playgroundPath, session, type Session } from './session';
import { cleanupPlayground, clearToasts, makeFileSource, onTestCleanup, sleep } from './testHelpers';
import { followVanished, missing, vanished } from './useModelCatalog';
import { focusNotice, holdNoticeFocus } from './viewState';

afterEach(() => {
  cleanupPlayground();
  document.body.innerHTML = '';
});

function safetensors(header: string, data = 8, claim?: number): Blob {
  const json = new TextEncoder().encode(header);
  const len = new DataView(new ArrayBuffer(8));
  len.setBigUint64(0, BigInt(claim ?? json.length), true);
  return new Blob([len.buffer, json, new Uint8Array(data)]);
}

describe('folo helpers', () => {
  it('validates safetensors headers, detects folo.quant metadata, and builds WASM detect options', async () => {
    expect(await looksLikeFolo(safetensors('{"__metadata__":{"folo.arch":"folo-n"}}'))).toBe(true);
    const jpeg = new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01])]);
    for (const bad of [jpeg, safetensors('{"a":1}', 0, 4096), safetensors('["a"]'), new Blob(['tiny'])]) {
      expect(await looksLikeFolo(bad)).toBe(false);
    }
    const unreadable = { size: 16, slice: () => ({ arrayBuffer: () => Promise.reject(new Error('unreadable')) }) } as unknown as Blob;
    expect(await looksLikeFolo(unreadable)).toBe(false);

    expect(await hasFoloQuantMetadata(safetensors('{"__metadata__":{"folo.arch":"folo2-n","folo.quant":"{\\"version\\":1}"}}'))).toBe(true);
    expect(await hasFoloQuantMetadata(safetensors('{"__metadata__":{"folo.arch":"folo2-n"}}'))).toBe(false);
    expect(await hasFoloQuantMetadata(new Blob(['tiny']))).toBe(false);

    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000 })).toEqual({ conf: 0.01, iou: 1, maxDet: 1000 });
    expect(buildWasmDetectOptions({ conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 } })).toEqual({
      conf: 0.01, iou: 1, maxDet: 1000, perClassConf: { 0: 0.4, 2: 0.75 }, confInclusive: true,
    });
  });
});

describe('session & Playground URL helpers', () => {
  const ds = { id: 'ds_1', name: 'shapes' } as Dataset;
  const img = { id: 'im 7', file: 'a.jpg', split: 'val' } as DatasetImage;

  it('scopes session to its server mode, round-trips URL params, and preserves in-flight imageRef', () => {
    const s = { source: null, pred: null, runOn: 'server', conf: 0.4, iou: 0.7, maxDet: 300, labels: true, scores: true, truth: false, hidden: [] } satisfies Session;
    hub.mode = 'live';
    session.set(s);
    expect(session.get()).toBe(s);
    hub.mode = 'mock';
    expect(session.get()).toBeNull();
    hub.mode = 'live';
    expect(session.get()).toBe(s);

    const path = playgroundPath({ model: 'm_a', source: { kind: 'dataset', ds, img, at: 12 }, conf: 0.5, iou: 0.7, maxDet: 300 });
    expect(path).toBe('/playground?model=m_a&dataset=ds_1&image=im+7&split=val&at=12&conf=0.5');
    expect(fromUrl(new URLSearchParams(path.split('?')[1]))).toEqual({
      model: 'm_a', image: { dataset: 'ds_1', image: 'im 7', split: 'val', at: 12 }, conf: 0.5, iou: null, maxDet: null,
    });

    expect(playgroundPath({ model: null, source: makeFileSource('x.png', { width: 1, height: 1 }), conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground');
    expect(fromUrl(new URLSearchParams('conf=2&iou=x&max=0&dataset=ds_1&image=i&split=nope'))).toEqual({
      model: null, image: null, conf: null, iou: null, maxDet: null,
    });

    const imageRef = { dataset: 'ds_2', image: 'im 9', split: 'val' as const, at: 4 };
    expect(playgroundPath({ model: 'm_b', source: null, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4');
    expect(playgroundPath({ model: 'm_b', source: { kind: 'dataset', ds, img, at: 12 }, imageRef, conf: 0.25, iou: 0.7, maxDet: 300 })).toBe('/playground?model=m_b&dataset=ds_2&image=im+9&split=val&at=4');
  });
});

describe('json formatting & tokenization', () => {
  it('round-trips JSON, keeps flat objects on one line, classifies tokens, and splits indented lines', () => {
    const v = {
      model_id: 'm_1', image: { width: 640, height: 480 },
      boxes: [{ class: 0, name: 'bolt', score: 0.93, x1: 1, y1: 2, x2: 3, y2: 4 }, { class: 1, name: 'nut "m6"', score: 0.5, x1: 5, y1: 6, x2: 7, y2: 8 }],
      empty: [], ok: true, none: null,
    };
    const text = jsonText(v);
    expect(JSON.parse(text)).toEqual(v);
    expect(text.split('\n')).toContain('  "image": { "width": 640, "height": 480 },');
    expect(text.split('\n').filter((l) => l.includes('"score"'))).toHaveLength(2);

    const t = jsonTokens({ a: 'x', b: 1, c: false });
    expect(t.filter((x) => x.t === 'key').map((x) => x.v)).toEqual(['"a"', '"b"', '"c"']);
    expect(t.find((x) => x.t === 'num')?.v).toBe('1');
    expect(t.find((x) => x.t === 'lit')?.v).toBe('false');

    const lines = jsonLines(jsonTokens(v));
    expect(lines.map((l) => ' '.repeat(l.indent) + l.tokens.map((x) => x.v).join(''))).toEqual(text.split('\n'));
    expect(lines.find((l) => l.tokens.some((x) => x.v === '"bolt"'))?.indent).toBe(4);
    expect(lines.every((l) => l.tokens.every((x) => !x.v.includes('\n')))).toBe(true);
  });
});

describe('vanished & missing model notifications', () => {
  const m = (id: string) => ({ id, name: `${id}-best` }) as Model;

  it('detects vanished/missing models and announces replacements once via followVanished', () => {
    expect(vanished(m('a'), m('b'), [m('b')])?.id).toBe('a');
    expect(vanished(m('a'), m('b'), [m('a'), m('b')])).toBeNull();
    expect(vanished(null, m('b'), [m('b')])).toBeNull();
    expect(vanished(m('a'), null, [])).toBeNull();

    expect(missing('m_gone', [m('a')])).toBe('m_gone');
    expect(missing('a', [m('a')])).toBeNull();
    expect(missing(null, [m('a')])).toBeNull();
    expect(missing('m_gone', [])).toBeNull();

    const list1 = signal<Model[]>([m('a'), m('b')]);
    const adopted1: string[] = [];
    const stop1 = createRoot((d) => (followVanished(() => list1.get()[0] ?? null, () => list1.get(), () => null, (id) => adopted1.push(id)), d));
    flushSync();
    list1.set([m('b')]);
    flushSync();
    list1.set([m('b'), m('c')]);
    flushSync();
    expect(adopted1).toEqual(['b']);
    expect(toast.items.map((t) => t.title)).toEqual(['a-best no longer exists']);
    stop1();

    clearToasts();
    const list2 = signal<Model[]>([]);
    const wanted = signal<string | null>('m_gone');
    const adopted2: string[] = [];
    const stop2 = createRoot((d) => (
      followVanished(() => list2.get().find((x) => x.id === wanted.get()) ?? list2.get()[0] ?? null, () => list2.get(), () => wanted.get(), (id) => (adopted2.push(id), wanted.set(id))),
      d
    ));
    flushSync();
    expect(toast.items).toEqual([]);
    list2.set([m('a'), m('b')]);
    flushSync();
    list2.set([m('a'), m('b'), m('c')]);
    flushSync();
    expect(adopted2).toEqual(['a']);
    expect(toast.items.map((t) => [t.title, t.detail])).toEqual([['The linked model was not found', 'It was deleted or the link is wrong. Showing a-best instead.']]);
    stop2();
  });
});

describe('focusNotice & holdNoticeFocus', () => {
  const mountStrip = () => {
    const strip = document.createElement('div');
    strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    return document.body.appendChild(strip);
  };

  it('focuses heading without scrolling when visible, scrolls nearest edge when off-screen, and restores focus across re-renders until user moves focus', async () => {
    const origScroll = Element.prototype.scrollIntoView;
    onTestCleanup(() => (Element.prototype.scrollIntoView = origScroll));

    const strip = mountStrip();
    const focusSpy = vi.spyOn(HTMLElement.prototype, 'focus');
    const into = vi.fn();
    Element.prototype.scrollIntoView = into;

    const h = focusNotice(strip)!;
    expect(document.activeElement).toBe(h);
    expect(h.tabIndex).toBe(-1);
    expect(focusSpy).toHaveBeenCalledWith({ preventScroll: true });
    expect(into).not.toHaveBeenCalled();

    vi.spyOn(h, 'getBoundingClientRect').mockReturnValue({ top: window.innerHeight + 40, bottom: window.innerHeight + 60, height: 20 } as DOMRect);
    focusNotice(strip);
    expect(into).toHaveBeenCalledWith({ block: 'nearest' });

    const stop = holdNoticeFocus(strip);
    expect(document.activeElement?.textContent).toBe('Prediction failed');
    strip.innerHTML = '<p class="title">Prediction failed</p><button>Retry</button>';
    await sleep(0);
    expect(document.activeElement).toBe(strip.querySelector('.title'));

    const retry = strip.querySelector('button')!;
    retry.focus();
    strip.querySelector('.title')!.remove();
    await sleep(0);
    expect(document.activeElement).toBe(retry);
    stop();
  });
});
