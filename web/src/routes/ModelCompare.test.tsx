// @vitest-environment happy-dom
// Trained-model selection, per-checkpoint evaluation lifecycle, responsive pairing and report actions.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { modelsChanged } from '$lib/api/models';
import type { ModelEval } from '$lib/api/types';
import { parse, router, section } from '$lib/router';
import { backPath } from '$lib/shell/shortcuts';
import ModelCompare from './ModelCompare';
import Models from './Models';
import {
  btn, captureDownloads, chooseOpt, click, deferred, flushMicro, openRoute, paletteItems, pressKey, q, qa, setViewportWidth,
  setupHub, stubClipboard, stubDialogEnv, stubMatchMedia, teardownRoute, textOf, typeIn, until,
} from './routeTestHarness.testing';

let api: MockApi;
beforeEach(() => { stubDialogEnv(); api = setupHub(); setViewportWidth(1440); });
afterEach(teardownRoute);

const pair = 'm_shapes_n,m_shapes_s';
const open = (ids = pair) => openRoute(`/models/compare?ids=${ids}`, () => <ModelCompare />);
const ready = () => until(() => q('#model-ap table[aria-busy="false"]'), 'evaluations settled');
const models = () => qa<HTMLAnchorElement>('#model-scores thead a').map(textOf);
const exportBtn = () => q<HTMLButtonElement>('[aria-label="Export model comparison"]')!;
const choose = (label: string, id: string) => chooseOpt(q<HTMLSelectElement>(`select[aria-label="${label}"]`)!, id);
const ids = () => router.route.query.get('ids');

describe('Compare models', () => {
  it('opens a dedicated Models route from the list and palette, leaving the engine measurements separate', async () => {
    const { target } = openRoute('/models', () => <Models />), link = await until(() => q<HTMLAnchorElement>('a[aria-label="Compare models"]', target));
    const route = parse(link.hash);
    expect([route.name, section(route.name), backPath(route), textOf(q('details.bench summary', target)).includes('Engine benchmarks')]).toEqual(['model-compare', 'models', '/models', true]);
    router.go('/models?group=ds_shapes%3Aval', { replace: true });
    await until(() => q('a.g-name[href="#/datasets/ds_shapes"]', target) && parse(link.hash).query.has('ids'), 'filtered models');
    expect(parse(link.hash).query.get('ids')).toBe(qa('tr[data-row]', target).slice(0, 2).map((tr) => tr.dataset.id).join(','));
    paletteItems().find((p) => p.label === 'Compare models')!.run();
    expect(router.route.name).toBe('model-compare');
  });

  it('uses both visible search results even when they belong to different groups', async () => {
    const { target } = openRoute('/models', () => <Models />), link = await until(() => q<HTMLAnchorElement>('a[aria-label="Compare models"]', target));
    typeIn(q<HTMLInputElement>('[aria-label="Filter models"]', target)!, 'shapes-n');
    await until(() => qa('tr[data-row]', target).length === 2);
    expect(parse(link.hash).query.get('ids')).toBe(qa('tr[data-row]', target).map((tr) => tr.dataset.id).join(','));
    typeIn(q<HTMLInputElement>('[aria-label="Filter models"]', target)!, 'does-not-match-any-model');
    expect(q<HTMLButtonElement>('button[aria-label="Compare models"]', target)?.disabled).toBe(true);
  });

  it('keeps keyboard focus on a replaced slot after evaluations settle', async () => {
    open(); await ready();
    const picker = q<HTMLSelectElement>('#compare-model-1')!;
    picker.focus(); choose('Model 2', 'm_fast_n'); await ready();
    expect([picker.isConnected, document.activeElement?.id]).toEqual([true, picker.id]);
    choose('Add model', 'm_shapes_s'); await ready(); expect(document.activeElement?.id).toBe('compare-model-add');
    choose('Add model', 'm_shapes_e5'); await ready(); expect(document.activeElement?.id).toBe('compare-model-3');
    click(btn(document.body, 'Set baseline')); await flushMicro(); expect(document.activeElement?.id).toBe('compare-model-baseline');
  });

  it('refreshes current evaluations together and requires an unchanged dataset revision', async () => {
    hub.mode = 'live';
    const detail = await api.dataset('ds_shapes'), revisions = vi.spyOn(api, 'dataset').mockResolvedValue({ ...detail, revision: 'first' }), reads = vi.spyOn(api, 'modelEval');
    open(); await ready();
    expect([q('#model-ap .delta .no-value'), revisions.mock.calls.length > 0]).toEqual([null, true]);
    revisions.mockResolvedValue({ ...detail, revision: 'new' }); choose('Add model', 'm_hard_s'); await ready();
    expect([reads.mock.calls.filter(([id]) => id === 'm_shapes_n').length, reads.mock.calls.filter(([id]) => id === 'm_shapes_s').length]).toEqual([2, 2]);
    revisions.mockResolvedValueOnce({ ...detail, revision: 'changed' }); choose('Model 3', 'm_fast_n'); await ready();
    expect([textOf(q('[aria-label="Evaluation context"]')).includes('same dataset revision'), Boolean(q('#model-ap .delta .no-value'))]).toEqual([true, true]);
  });

  it('reconciles missing and duplicate IDs, replaces, adds, changes baseline and removes without re-evaluating peers', async () => {
    const reads = vi.spyOn(api, 'modelEval');
    open('gone,m_shapes_n,m_shapes_n'); await ready();
    expect([ids(), document.body.textContent?.includes('Unavailable models: gone'), textOf(q('#model-scores tbody tr .delta')).includes('+0.060')]).toEqual([pair, true, true]);
    click(btn(document.body, 'Set baseline'));
    expect([ids(), textOf(q('#model-scores tbody tr .delta')).includes('-0.060')]).toEqual(['m_shapes_s,m_shapes_n', true]);
    expect([pressKey(window, 'b').defaultPrevented, ids(), reads.mock.calls.length]).toEqual([true, pair, 2]);
    choose('Model 2', 'm_fast_n'); expect(ids()).toBe('m_shapes_n,m_fast_n');
    choose('Add model', 'm_shapes_s'); choose('Add model', 'm_shapes_e5'); await ready();
    expect([ids(), q('select[aria-label="Add model"]'), textOf(q('[aria-label="Evaluation context"]')).includes('Imported or published')]).toEqual(['m_shapes_n,m_fast_n,m_shapes_s,m_shapes_e5', null, true]);
    click(q('button[aria-label="Remove shapes-n-best"]')!); click(q('button[aria-label="Remove shapes-n-early"]')!);
    expect([models(), qa('button[aria-label^="Remove "]').length, qa<HTMLSelectElement>('.slot select').map((el) => el.value)]).toEqual([['fasteners-n-best', 'shapes-s-best'], 0, ids()?.split(',')]);
  });

  it('shows pairs on phones, pages all tables together and exports every model and both AP metrics', async () => {
    const media = stubMatchMedia(true), copied = stubClipboard(), downloads = captureDownloads();
    open(`${pair},m_hard_s`); await ready();
    expect([models(), qa('#model-ap tbody tr').length]).toEqual([['shapes-n-best', 'shapes-s-best'], 3]);
    click(q('button[aria-label="Next model"]')!);
    expect([models(), qa('#model-ap tbody tr').length, qa('#model-details thead a').map(textOf)]).toEqual([['shapes-n-best', 'shapes-hard-s-last'], 6, models()]);
    click(btn(document.body, 'AP50')); expect(q('#model-ap table')?.getAttribute('aria-label')).toBe('Per-class AP50');
    click(q('button[aria-label="Set baseline for shapes-hard-s-last"]')!);
    expect([models(), router.route.query.get('ap')]).toEqual([['shapes-hard-s-last', 'shapes-n-best'], '50']);
    click(exportBtn()); click(await until(() => q('[role="menuitem"]'), 'export sheet')); await until(() => downloads.raw.length, 'downloaded');
    const csv = (await downloads.read())[0]!;
    expect([csv.filename, csv.text.includes('shapes-hard-s-last (baseline),shapes-n-best,shapes-n-best delta vs baseline,shapes-s-best'), csv.text.includes('per_class_ap50_95,circle'), csv.text.includes('per_class_ap50,circle')])
      .toEqual(['shapes-hard-s-last-vs-shapes-n-best-vs-shapes-s-best-compare.csv', true, true, true]);
    media.setPhone(false); expect(models()).toHaveLength(3);
    click(exportBtn()); click(btn(document.body, 'Copy Markdown'));
    expect(copied).toHaveBeenCalledWith(expect.stringContaining('## Per-class AP50-95'));
  });

  it('restores the paged model and AP metric together, keeping the same columns as desktop', async () => {
    const media = stubMatchMedia(true), reads = vi.spyOn(api, 'modelEval');
    open(`${pair},m_hard_s`); await ready();
    const entry = router.entry;
    click(q('button[aria-label="Next model"]')!); click(btn(document.body, 'AP50'));
    expect([router.entry, reads.mock.calls.length]).toEqual([entry, 3]);
    const saved = location.hash;
    openRoute('/models', () => <Models />); openRoute(saved, () => <ModelCompare />); await ready();
    expect([textOf(q('.pager')).includes('shapes-hard-s-last · 2 of 2'), q('#model-ap table')?.getAttribute('aria-label')]).toEqual([true, 'Per-class AP50']);
    const columns = (index: number) => ['model-scores', 'model-ap', 'model-details'].map((p) => qa(`#${p} tr > :nth-child(${index})`).map(textOf));
    const phone = columns(3);
    expect(qa('thead a').map(textOf)).toEqual(Array(3).fill(['shapes-n-best', 'shapes-hard-s-last']).flat());
    media.setPhone(false); expect([models(), columns(4)]).toEqual([['shapes-n-best', 'shapes-s-best', 'shapes-hard-s-last'], phone]);
    media.setPhone(true); click(q('button[aria-label="Next model"]')!);
    expect([models(), router.route.query.has('peer')]).toEqual([['shapes-n-best', 'shapes-s-best'], false]);
  });

  it('tracks a peer by ID through removal and falls back when that peer is removed', async () => {
    stubMatchMedia(true); open(`${pair},m_hard_s,m_shapes_e5`); await ready();
    click(q('button[aria-label="Previous model"]')!); click(q('button[aria-label="Remove shapes-s-best"]')!);
    expect([router.route.query.get('peer'), textOf(q('.pager')).includes('shapes-n-early · 2 of 2'), models(), qa('#model-ap thead a').map(textOf)])
      .toEqual(['m_shapes_e5', true, ['shapes-n-best', 'shapes-n-early'], ['shapes-n-best', 'shapes-n-early']]);
    click(q('button[aria-label="Remove shapes-n-early"]')!);
    expect([router.route.query.has('peer'), q('.pager'), models(), qa('#model-ap thead a').map(textOf)])
      .toEqual([false, null, ['shapes-n-best', 'shapes-hard-s-last'], ['shapes-n-best', 'shapes-hard-s-last']]);
  });

  it('keeps other results through an evaluation failure and retries only the failed model', async () => {
    const wait = deferred<ModelEval>(), get = api.modelEval.bind(api), reads = vi.spyOn(api, 'modelEval').mockImplementationOnce(() => wait.promise);
    open(); await until(() => q('#model-ap tbody .value'));
    expect([exportBtn().disabled, Boolean(q('#model-ap tbody .delta .no-value'))]).toEqual([true, true]);
    wait.reject(new ApiError(404, 'no_matching_dataset', 'No match')); await ready();
    expect([document.body.textContent?.includes('No dataset has matching classes'), q('#model-scores .up'), exportBtn().disabled]).toEqual([true, null, false]);
    reads.mockImplementation(get); click(q('button[aria-label^="Retry evaluation"]')!); await ready();
    expect([reads.mock.calls.map(([id]) => id), q('#model-ap .delta .no-value'), Boolean(q('#model-ap .up, #model-ap .down')), q('#model-scores .up, #model-scores .down'), q('#model-scores')?.textContent?.includes('split unverified')])
      .toEqual([['m_shapes_n', 'm_shapes_s', 'm_shapes_n'], null, true, null, true]);
  });

  it('keeps evaluation results when another run prepends a checkpoint', async () => {
    const inventory = await api.models(), reads = vi.spyOn(api, 'modelEval');
    open(); await ready();
    vi.spyOn(api, 'models').mockResolvedValue([{ ...inventory[0]!, id: 'new', name: 'new weights' }, ...structuredClone(inventory)]);
    modelsChanged(); await until(() => q('select[aria-label="Add model"] optgroup option[value="new"]'));
    expect([reads.mock.calls.length, exportBtn().disabled]).toEqual([2, false]);
  });

  it('retries stale inventory and dataset information in one action', async () => {
    open(); await ready();
    const list = vi.spyOn(api, 'models').mockRejectedValueOnce(new Error('offline')), context = vi.spyOn(api, 'datasets').mockRejectedValueOnce(new Error('offline'));
    modelsChanged(); await until(() => document.body.textContent?.includes('Could not refresh the models')); await flushMicro();
    click(btn(document.body, 'Retry')); await until(() => !qa('button').some((b) => textOf(b) === 'Retry'));
    expect([list.mock.calls.length, context.mock.calls.length, exportBtn().disabled]).toEqual([2, 2, false]);
  });

  it('drops late responses from replaced weights and a previous server, including identical IDs', async () => {
    const old = deferred<ModelEval>(), replacement = deferred<ModelEval>(), first = await api.modelEval('m_shapes_n'), inventory = await api.models(), get = api.modelEval.bind(api);
    let ask = 0;
    vi.spyOn(api, 'modelEval').mockImplementation((id) => id !== 'm_shapes_n' ? get(id) : ++ask === 1 ? old.promise : replacement.promise);
    open(); await until(() => q('#model-ap tbody .value'));
    vi.spyOn(api, 'models').mockResolvedValue(inventory.map((m) => m.id === 'm_shapes_n' ? { ...m, name: 'replacement' } : m));
    modelsChanged(); await until(() => ask === 2);
    old.resolve({ ...first, dataset_name: 'stale report' }); await flushMicro();
    expect([models()[0], exportBtn().disabled, document.body.textContent?.includes('stale report')]).toEqual(['replacement', true, false]);
    const next = new MockApi('normal', 0); vi.spyOn(next, 'modelEval').mockResolvedValue({ ...first, dataset_name: 'new server' });
    hub.api = next; hub.epoch++; flush(); await ready();
    replacement.resolve({ ...first, dataset_name: 'old server' }); await flushMicro();
    expect([models()[0], qa('#model-ap .source').map(textOf).every((s) => s.includes('new server')), document.body.textContent?.includes('old server')]).toEqual(['shapes-n-best', true, false]);
  });

  it('can recover a failed model list and handles too few checkpoints', async () => {
    vi.spyOn(api, 'models').mockRejectedValueOnce(new Error('List unavailable')).mockResolvedValue([]);
    open(); click(await until(() => qa('button').find((b) => textOf(b) === 'Retry')));
    await until(() => document.body.textContent?.includes('Two models needed'));
    expect(q('#model-scores')).toBeNull();
  });

  it('only evaluates available models and never rewrites a new route when a previous list resolves', async () => {
    const inventory = await api.models(), waiting = deferred<typeof inventory>(), refresh = deferred<typeof inventory>(), reads = vi.spyOn(api, 'modelEval');
    vi.spyOn(api, 'models').mockReturnValueOnce(waiting.promise).mockReturnValueOnce(refresh.promise);
    open('not-a-model'); waiting.resolve(inventory.slice(0, 1));
    await until(() => document.body.textContent?.includes('Two models needed'));
    expect(reads).not.toHaveBeenCalled();
    modelsChanged(); flush(); router.go('/models', { replace: true }); refresh.resolve(inventory); await flushMicro();
    expect([router.location.path, reads.mock.calls.length]).toEqual(['/models', 0]);
  });
});
