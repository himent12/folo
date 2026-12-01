// @vitest-environment happy-dom
// New run: URL prefill/links, session draft persistence, unavailable datasets, keyboard shortcuts, run naming, queue
// state, cross-size start weights, out-of-range epochs, empty dataset state, and missing `?from=` runs.
import { flush as flushSync, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/index';
import { RECHECK } from '$lib/api/datasetReads';
import { MockApi, type Scenario } from '$lib/api/mock';
import { parse, router } from '$lib/router';
import { errorDetail, toast } from '$lib/ui/toast';
import {
  chooseOpt,
  click,
  fireKey,
  openRunNew,
  q,
  qa,
  resetSubcase,
  submitForm,
  teardownRoute,
  tickFake,
  typeIn,
  unmountViews,
  until,
} from './routeTestHarness.testing';

afterEach(teardownRoute);

const open = (query = '', opts: { scenario?: Scenario; api?: MockApi; clearSession?: boolean; waitFor?: 'name' | 'dataset' | 'none' } = {}) =>
  openRunNew({ query, scenario: opts.scenario ?? 'gpu-unplugged', api: opts.api, clearSession: opts.clearSession ?? true, waitFor: opts.waitFor });
const inp = (t: HTMLElement, id: string) => q<HTMLInputElement>(`input#${id}`, t)!;
const val = (t: HTMLElement, id: string) => inp(t, id).value;
const dsVal = (t: HTMLElement) => q<HTMLInputElement>('input[name="dataset"]:checked', t)?.value;
const starts = (t: HTMLElement) => qa<HTMLButtonElement>('button[type="submit"]', t);
const startsDisabled = (t: HTMLElement) => {
  const startButtons = starts(t);
  return startButtons.length > 0 && startButtons.every((b) => b.disabled);
};
const startsEnabled = (t: HTMLElement) => {
  const startButtons = starts(t);
  return startButtons.length > 0 && startButtons.every((b) => !b.disabled);
};
const asked = (spy: { mock: { calls: unknown[][] } }, id: string) =>
  spy.mock.calls.filter((c) => c[0] === id || (c[0] as { dataset_id?: string })?.dataset_id === id).length;

describe('New run from a link & session draft', () => {
  async function fromSeed(seed: number, api = new MockApi('gpu-unplugged', 0)) {
    const run = api.run.bind(api);
    vi.spyOn(api, 'run').mockImplementation(async (id: string) => ({ ...(await run(id)), config: { ...(await run(id)).config, seed } }));
    const res = await open('?from=run_a2f0', { api });
    await until(() => (val(res.target, 'name').includes('retry') ? true : null), 'the copy');
    return { ...res, el: inp(res.target, 'seed') };
  }

  it('honors ?epochs= and ?from= seeds (over 2^32-1 verbatim, over 2^53-1 omitted across reload until valid)', async () => {
    const { target: tEp } = await open('?from=run_a2f0&epochs=40');
    await until(() => val(tEp, 'epochs') === '40', 'epochs 40');

    const { target: tBig, el: bigEl } = await fromSeed(4294967296);
    expect([bigEl.value, q('#seed-error', tBig), (q('#start-why', tBig)?.textContent ?? '').includes('Seed')]).toEqual(['4294967296', null, false]);

    const why = "The copied run's seed is over 9,007,199,254,740,991, more than Studio holds exactly. Enter a seed.";
    const { api, target, el } = await fromSeed(2 ** 53);
    expect([el.value, q('#seed-error', target)?.textContent, q('#start-why', target)?.textContent]).toEqual(['', why, `Seed: ${why}`]);
    const cli = q('details.cli', target)!;
    expect([q('button[aria-label^="Copy"]', cli), q('code', cli), q('.cli-note', cli)?.textContent]).toEqual([
      null, null, 'Enter a seed first: the command needs one.',
    ]);

    unmountViews();
    const { target: t2 } = await open('?from=run_a2f0', { api, clearSession: false });
    const el2 = inp(t2, 'seed');
    expect([el2.value, q('#seed-error', t2)?.textContent]).toEqual(['', why]);
    typeIn(el2, '12');
    expect([q('#seed-error', t2), Boolean(q('details.cli button[aria-label="Copy command"]', t2)), q('details.cli code', t2)?.textContent?.includes('--seed 12')]).toEqual([
      null, true, true,
    ]);
    typeIn(el2, '');
    expect(q('#seed-error', t2)?.textContent).toBe('A whole number from 0 to 9,007,199,254,740,991.');
  });

  it('persists tab drafts across navigation, clears on start, overlays/follows URL links, and ignores malformed drafts', async () => {
    const { api, target } = await open();
    typeIn(inp(target, 'name'), 'my-draft');
    typeIn(inp(target, 'epochs'), '7');
    const { target: t2 } = await open('', { api, clearSession: false });
    expect([val(t2, 'name'), val(t2, 'epochs')]).toEqual(['my-draft', '7']);
    vi.spyOn(api, 'createRun');
    await submitForm(t2);
    await until(() => router.route.path.startsWith('/runs/run_'), 'the new run');
    const { target: t3 } = await open('', { api, clearSession: false });
    expect([val(t3, 'name') !== 'my-draft', val(t3, 'epochs')]).toEqual([true, '100']);

    // Link overrides draft, link's own draft restores whole, and live URL changes apply.
    const { target: t4 } = await open('', { api, clearSession: true });
    typeIn(inp(t4, 'epochs'), '7');
    const first = dsVal(t4)!;
    expect(first).not.toBe('ds_shapes');
    const { target: t5 } = await open('?dataset=ds_shapes', { api, clearSession: false });
    expect([dsVal(t5), val(t5, 'epochs')]).toEqual(['ds_shapes', '7']);
    click(q<HTMLInputElement>(`input[name="dataset"][value="${first}"]`, t5)!);
    const { target: t6 } = await open('?dataset=ds_shapes', { api, clearSession: false });
    expect(dsVal(t6)).toBe(first);

    const { target: t7 } = await open('?dataset=ds_shapes', { api, clearSession: true });
    typeIn(inp(t7, 'epochs'), '7');
    const other = qa<HTMLInputElement>('input[name="dataset"]', t7).find((i) => i.value !== 'ds_shapes')!.value;
    router.route = parse(`#/runs/new?dataset=${other}`);
    await until(() => dsVal(t7) === other, 'the linked dataset');
    expect([val(t7, 'epochs'), /^shapes-/.test(val(t7, 'name'))]).toEqual(['7', false]);
    router.route = parse('#/runs/new?dataset=ds_shapes');
    await until(() => dsVal(t7) === 'ds_shapes', 'the first link');
    expect([val(t7, 'epochs'), router.route.path + router.route.query]).toEqual(['7', '/runs/newdataset=ds_shapes']);

    // Malformed draft falls back to defaults and overwrites with sound shape.
    const kept = JSON.parse(sessionStorage.getItem('folo.runNew.draft')!);
    sessionStorage.setItem('folo.runNew.draft', JSON.stringify({ ...kept, augment: { ...kept.augment, hsv: null } }));
    const { target: t8 } = await open('', { api, clearSession: false });
    expect([val(t8, 'epochs'), JSON.parse(sessionStorage.getItem('folo.runNew.draft')!).augment.hsv]).toEqual(['100', [0.015, 0.7, 0.4]]);
  });
});

describe('New run: unavailable datasets, keyboard, naming, queue, and edge states', () => {
  it('marks missing dataset folders across visits (rechecking after RECHECK) and reports removed datasets without switching', async () => {
    const api = new MockApi('gpu-unplugged', 0);
    const read = vi.spyOn(api, 'dataset').mockImplementation(async (id: string) => {
      if (id === 'ds_shapes_hard') throw new ApiError(404, 'path_not_found', 'the folder of dataset shapes-hard is gone');
      return MockApi.prototype.dataset.call(api, id);
    });
    const [images, estimate] = [vi.spyOn(api, 'datasetImages'), vi.spyOn(api, 'estimateRun')];
    const { target } = await open('?dataset=ds_shapes_hard', { api });
    expect(q('input[name="dataset"][value="ds_shapes_hard"]', target)!.closest('.card')!.querySelector('.badge')?.textContent).toBe('Folder missing');
    expect([startsDisabled(target), q('#start-why', target)?.textContent]).toEqual([true, 'Dataset: Folder missing: put it back, or pick another dataset.']);
    await new Promise((r) => setTimeout(r, 50));
    expect([asked(read, 'ds_shapes_hard'), asked(images, 'ds_shapes_hard'), asked(estimate, 'ds_shapes_hard')]).toEqual([1, 0, 0]);

    const { target: t2 } = await open('?dataset=ds_shapes_hard', { api, clearSession: false });
    await until(() => q('.card .badge', t2)?.textContent === 'Folder missing', 'the mark');
    expect(asked(read, 'ds_shapes_hard')).toBe(1);

    read.mockRestore();
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + RECHECK + 1);
    const { target: t3 } = await open('?dataset=ds_shapes_hard', { api, clearSession: false });
    await until(() => startsEnabled(t3), 'Start');
    expect(q('.card .badge', t3)).toBeNull();

    // Removed dataset reports reason rather than silently picking another.
    resetSubcase();
    const a2 = new MockApi('gpu-unplugged', 0);
    const [imgs2, est2] = [vi.spyOn(a2, 'datasetImages'), vi.spyOn(a2, 'estimateRun')];
    vi.spyOn(a2, 'runs').mockImplementation(async () => {
      const list = await MockApi.prototype.runs.call(a2);
      return [{ ...list[0]!, config: { ...list[0]!.config, dataset_id: 'ds_gone' }, dataset: { name: 'shapes-five', classes: [] } }, ...list.slice(1)];
    });
    const { target: t4 } = await open('?dataset=ds_gone', { api: a2 });
    await until(() => q('#start-why', t4)?.textContent?.includes('removed'), 'the line');
    expect([
      dsVal(t4),
      q('#start-why', t4)?.textContent,
      q('#dataset-error', t4)?.textContent,
      asked(imgs2, 'ds_gone'),
      asked(est2, 'ds_gone'),
    ]).toEqual([undefined, 'Dataset: shapes-five was removed: pick a dataset.', 'shapes-five was removed: pick a dataset.', 0, 0]);
    click(q<HTMLInputElement>('input[name="dataset"][value="ds_shapes"]', t4)!);
    await until(() => startsEnabled(t4), 'Start');
    expect(q('#dataset-error', t4)).toBeNull();
  });

  it('handles keyboard shortcuts, Seed stepping, run name normalization/validation, and busy vs free queue announcements', async () => {
    const { api, target } = await open();
    const create = vi.spyOn(api, 'createRun');
    expect([fireKey(inp(target, 'epochs'), 'Enter').defaultPrevented, fireKey(inp(target, 'name'), 'Enter').defaultPrevented]).toEqual([true, true]);
    await tick();
    expect(create).not.toHaveBeenCalled();

    const seed = inp(target, 'seed');
    const step = (from: string, key: string) => {
      typeIn(seed, from);
      const e = fireKey(seed, key);
      flushSync();
      return [seed.value, e.defaultPrevented];
    };
    expect([
      step('7', 'ArrowUp'),
      step('007', 'ArrowDown'),
      step('0', 'ArrowDown'),
      step('9007199254740991', 'ArrowUp'),
      step('1.5', 'ArrowUp'),
      step('', 'ArrowDown'),
    ]).toEqual([['8', true], ['6', true], ['0', true], ['9007199254740991', true], ['1.5', false], ['', false]]);
    typeIn(seed, '0');

    // Run name spaces->dashes on blur, duplicate warning, and >64 char refusal.
    const name = inp(target, 'name');
    const hint = () => q('#name-hint', target)?.textContent;
    typeIn(name, 'my first run');
    expect([hint(), q('#name-error', target)]).toEqual(['Saved as my-first-run: letters, digits, dot, dash and underscore.', null]);
    name.dispatchEvent(new Event('blur'));
    flushSync();
    expect([name.value, hint()]).toEqual(['my-first-run', undefined]);
    const other = (await api.runs())[0]!.name;
    typeIn(name, other);
    expect(hint()).toBe(`A run called ${other} already exists. Pick another name to tell them apart.`);
    typeIn(name, 'x'.repeat(65));
    expect([q('#name-error', target)?.textContent, q('#start-why', target)?.textContent]).toEqual([
      'At most 64 characters (this one has 65).',
      'Run name: At most 64 characters (this one has 65).',
    ]);
    typeIn(name, 'my second run');

    const tip = q('.start .start-tip', target)!;
    tip.dispatchEvent(new Event('pointerenter'));
    const label = q('button', tip)!.textContent!.trim();
    await until(() => document.getElementById('folo-tooltip')?.textContent?.includes(label), 'the tooltip');
    expect(qa('#folo-tooltip kbd').map((k) => k.textContent)).toEqual(['Ctrl', '↵']);
    fireKey(inp(target, 'epochs'), 'Enter', { ctrlKey: true });
    await until(() => create.mock.calls.length === 1, 'the start');
    expect(create.mock.calls[0]![0].name).toBe('my-second-run');

    // Queue position & toast on busy vs free machine.
    const said = vi.spyOn(toast, 'success');
    const { api: qApi, target: tQ } = await open();
    const runs = await qApi.runs();
    const training = runs.find((r) => r.status === 'running' && !r.cloud)!;
    const waiting = runs.filter((r) => r.queue_position != null).length;
    expect(waiting).toBe(2);
    const line = await until(() => q('.summary .ahead', tQ), 'the queue line');
    expect(line.textContent?.startsWith(`${training.name} is training and ${waiting} runs wait: this run will be 3rd in the queue`)).toBe(true);
    expect([q('.start button[type="submit"]', tQ)?.textContent?.trim(), q('.dock button[type="submit"]', tQ)?.textContent?.trim()]).toEqual(['Queue run', 'Queue run']);
    const run = { ...(await qApi.run(training.id)), id: 'run_q2', name: 'q-two', status: 'queued' as const, queue_position: waiting + 1 };
    vi.spyOn(qApi, 'createRun').mockResolvedValue(run);
    await submitForm(tQ);
    await until(() => said.mock.calls.length, 'the toast');
    expect(said.mock.calls[0]![0]).toBe('Queued q-two');
    expect(said.mock.calls[0]![1]).toMatch(/^3rd in queue · /);

    vi.mocked(qApi.createRun).mockResolvedValue({ ...run, queue_position: 1 });
    said.mockClear();
    vi.spyOn(qApi, 'runs').mockResolvedValue(runs.filter((r) => !['queued', 'running', 'stopping'].includes(r.status)));
    const { target: tFree } = await open('', { api: qApi, clearSession: true });
    expect([q('.summary .ahead', tFree), q('.start button[type="submit"]', tFree)?.textContent?.trim()]).toEqual([null, 'Start training']);
    await submitForm(tFree);
    await until(() => said.mock.calls.length, 'the toast');
    expect(said.mock.calls[0]![0]).toBe('Started q-two');
  });

  it('handles zero-train datasets, cross-size trained models, out-of-range epochs, empty datasets, missing ?from=, and remote removal', async () => {
    const zApi = new MockApi('gpu-unplugged', 0);
    const realDs = zApi.dataset.bind(zApi);
    vi.spyOn(zApi, 'dataset').mockImplementation(async (id) => (id === 'ds_shapes' ? { ...(await realDs(id)), splits: { train: 0, val: 0, test: 72 } } : realDs(id)));
    const zAsk = vi.spyOn(zApi, 'estimateRun');
    const { target: tZ } = await open('?dataset=ds_shapes', { api: zApi });
    await until(() => q('#dataset-error', tZ), 'the dataset error');
    expect([
      q('#dataset-error', tZ)!.textContent,
      q('#start-why', tZ)?.textContent,
      startsDisabled(tZ),
      qa('.summary .est dd', tZ).map((d) => d.textContent),
      zAsk.mock.calls.filter(([c]) => c.dataset_id === 'ds_shapes').length,
    ]).toEqual([
      'No training images (72 in test). Training needs images in a train split: pick another dataset, or add training images to this one.',
      'Dataset: No training images (72 in test).',
      true,
      ['—no estimate', '—no estimate'],
      0,
    ]);

    // Cross-size trained models + out-of-range epochs.
    const cApi = new MockApi('gpu-unplugged', 0);
    const realM = cApi.models.bind(cApi);
    vi.spyOn(cApi, 'models').mockImplementation(async (...a) => (await realM(...a)).filter((m) => m.arch === 'folo-n'));
    const { target: tC } = await open('', { api: cApi });
    expect(q<HTMLInputElement>('input[name="arch"]:checked', tC)?.value).toBe('folo-s');
    const sel = q<HTMLSelectElement>('select#weights', tC)!;
    const others = await until(() => qa<HTMLOptionElement>('optgroup[label="folo-n: switches the size"] option', sel).filter((o) => o.value).length || null, 'folo-n models');
    const trained = (await realM()).filter((m) => m.arch === 'folo-n' && m.fused !== true && m.source !== 'published').length;
    expect([others, q('#weights-hint', tC)?.textContent]).toEqual([
      trained,
      `No trained folo-s models yet. ${trained} trained folo-n models are in the list: picking one switches the size.`,
    ]);
    const opt = q<HTMLOptionElement>('optgroup[label="folo-n: switches the size"] option', sel)!;
    chooseOpt(sel, opt.value);
    expect([q<HTMLInputElement>('input[name="arch"]:checked', tC)?.value, sel.value, q('#weights-error', tC)]).toEqual(['folo-n', opt.value, null]);

    const est = () => qa('.summary .est > dd.num', tC).map((d) => d.textContent);
    for (const bad of ['99999', '0']) {
      typeIn(inp(tC, 'epochs'), bad);
      expect([Boolean(q('#epochs-error', tC)), est()]).toEqual([true, ['—no estimate', '—no estimate']]);
    }
    typeIn(inp(tC, 'epochs'), '20');
    await until(() => !est().includes('—no estimate'), 'the figures');
    expect(est()[1]).toMatch(/\d/);

    // Empty datasets state.
    const { target: tEmpty } = await open('', { scenario: 'empty', waitFor: 'none' });
    await until(() => tEmpty.textContent?.includes('Add a dataset first'), 'the empty state');
    expect(qa<HTMLAnchorElement>('a', tEmpty).map((a) => [a.textContent?.trim(), a.getAttribute('href')])).toEqual([
      ['Add dataset', '#/datasets?add=folder'],
      ['Generate sample set', '#/datasets?add=synthetic'],
    ]);

    // Missing ?from= strips agent-only hints & errorDetail helper.
    const mApi = new MockApi('gpu-unplugged', 0);
    vi.spyOn(mApi, 'run').mockRejectedValue(new ApiError(404, 'run_not_found', "run 'run_nope' does not exist", 'list_runs (MCP) or GET /api/runs lists the runs that exist'));
    await open('?from=run_nope', { api: mApi });
    const t = await until(() => toast.items.find((x) => x.title === 'Run to copy not found'), 'the toast');
    expect([t.detail, JSON.stringify(toast.items).includes('MCP')]).toEqual([
      'It was deleted or the link is wrong. The form starts from the defaults.',
      false,
    ]);
    unmountViews();
    expect(toast.items.find((x) => x.title === 'Run to copy not found')).toBeUndefined();
    expect(errorDetail(new ApiError(404, 'model_not_found', 'No model m_x.', 'list_models (MCP) or GET /api/models lists them'))).toBe('No model m_x.');
    expect(errorDetail(new ApiError(409, 'busy', 'a run is active', 'stop it first'))).toBe('A run is active. Stop it first.');

    // Remote dataset removal detected on poll.
    resetSubcase();
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const rApi = new MockApi('gpu-unplugged', 0);
    const { target: tRem } = await open('', { api: rApi });
    const id = await until(() => dsVal(tRem), 'a picked dataset');
    const name = (await rApi.datasets()).find((d) => d.id === id)!.name;
    expect(q('#start-why', tRem)?.textContent ?? '').not.toContain('removed');
    const list = rApi.datasets.bind(rApi);
    vi.spyOn(rApi, 'datasets').mockImplementation(async () => (await list()).filter((d) => d.id !== id));
    await tickFake(5000);
    const why = await until(() => (q('#start-why', tRem)?.textContent?.includes('removed') ? q('#start-why', tRem) : null), 'the removal');
    expect([why.textContent?.includes(`${name} was removed`), startsDisabled(tRem)]).toEqual([true, true]);
  });
});
