// @vitest-environment happy-dom
// Models of other vision tasks (`task`): listed on the Models pages, never picked or offered where a detector is needed.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { Model } from '$lib/api/types';
import { parse } from '$lib/router';
import { toast } from '$lib/ui/toast';
import Benchmark from './Benchmark';
import ModelPage from './Model';
import ModelCompare from './ModelCompare';
import Models from './Models';
import Playground from './Playground';
import { session } from './playground/session';
import { openRoute, openRunNew, q, qa, stubDialogEnv, stubMatchMedia, teardownRoute, textOf, until } from './routeTestHarness.testing';
import VideoActiveLearning from './VideoActiveLearning';

const SEG = 'm_seg';
let api: MockApi, seg: Model;
beforeEach(async () => {
  stubDialogEnv(); session.set(null);
  api = new MockApi('normal', 0); api.imageUrl = async () => 'data:,';
  // First in the list, with the classes of a detector and the best score: what a default or a ranking would pick.
  const all = await api.models(), like = all.find((m) => m.id === 'm_shapes_n')!;
  seg = { ...like, id: SEG, name: 'shapes-seg', task: 'segment', metrics: { ...like.metrics!, map50_95: 0.999 } };
  vi.spyOn(api, 'models').mockResolvedValue([seg, ...all]);
  const model = api.model.bind(api); vi.spyOn(api, 'model').mockImplementation(async (id: string) => (id === SEG ? seg : model(id)));
  const modelEval = api.modelEval.bind(api);
  vi.spyOn(api, 'modelEval').mockImplementation(async (id: string) => { if (id === SEG) throw new ApiError(501, 'not_implemented', 'a segment model'); return modelEval(id); });
});
afterEach(() => { session.set(null); teardownRoute(); });

const offered = (el: HTMLSelectElement) => [...el.options].map((o) => o.value);
/** The value and the choices of a model select once it has loaded, without the segmentation model. */
async function picked(root: ParentNode, sel: string, detector = 'm_shapes_n') {
  const el = await until(() => { const s = q<HTMLSelectElement>(sel, root); return s && offered(s).includes(detector) && s; }, sel);
  expect(offered(el)).not.toContain(SEG);
  return el.value;
}

describe('models of other vision tasks', () => {
  it('are listed on the Models page, which compares detectors only', async () => {
    const { target } = openRoute('/models?q=shapes', () => <Models />, { api });
    await until(() => q(`tr[data-id="${SEG}"]`, target), 'the segmentation model');
    const compare = await until(() => q<HTMLAnchorElement>('a[aria-label="Compare models"]', target), 'Compare'), ids = parse(compare.hash).query.get('ids')!.split(',');
    expect([ids.length, ids.includes(SEG)]).toEqual([2, false]);
  });

  it('have a page without the actions the server refuses', async () => {
    const actions = (root: ParentNode) => qa('header a, header button', root).map(textOf);
    const { target } = openRoute(`/models/${SEG}`, () => <ModelPage />, { api });
    const why = await until(() => qa('.desc', target).find((p) => /task is segment/.test(textOf(p))), 'the reason');
    expect([textOf(why), actions(target).filter((a) => /Try|Compare|Fine-tune|Export|RL/.test(a))]).toEqual(['Its task is segment. The server can run, evaluate, export and train detectors only.', []]);
    const { target: detector } = openRoute('/models/m_shapes_n', () => <ModelPage />, { api });
    await until(() => ['Compare', 'Fine-tune', 'Export', 'Try in Playground'].every((a) => actions(detector).includes(a)), 'the actions of a detector');
  });

  it('are not picked in the video workflow', async () => {
    const { target } = openRoute('/datasets/label/video', () => <VideoActiveLearning />, { api });
    expect(await picked(target, 'select[id$="-primary"]')).toBe((await api.models())[1]!.id);
    await picked(target, 'select[id$="-compare"]');
  });

  it('are not picked in the Playground', async () => {
    stubMatchMedia();
    const { target } = openRoute('/playground', () => <Playground />, { api });
    expect(await picked(target, 'select')).toBeTruthy();
  });

  it('are not compared, even from a link', async () => {
    const { target } = openRoute(`/models/compare?ids=${SEG},m_shapes_n`, () => <ModelCompare />, { api });
    expect(await picked(target, '#compare-model-0')).toBe('m_shapes_n');
    await picked(target, '#compare-model-1', (await until(() => q<HTMLSelectElement>('#compare-model-1', target), 'the second model')).value);
  });

  it('are not offered as weights of a run, and a link to one says why', async () => {
    const { target } = await openRunNew({ query: `?weights=${SEG}`, scenario: 'normal', api });
    const note = await until(() => toast.items.find((t) => t.title === 'Cannot fine-tune from this model'), 'the reason');
    expect(note.detail).toBe('shapes-seg is a segment model, and runs train detectors. Starting from scratch instead.');
    expect(await picked(target, 'select#weights')).toBe('none');
  });

  it('are not offered as entries of a benchmark', async () => {
    const { target } = openRoute('/benchmarks/bn_3c90?add=model', () => <Benchmark />, { api });
    expect(await picked(target, 'dialog[open] select[id$="-model"]', 'm_fast_n')).toBeTruthy();
  });
});
