// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { ModelEval } from '$lib/api/types';
import { metric } from '$lib/format';
import { parse, router } from '$lib/router';
import Model from './Model';
import { click, deferred, kvDd, q, qa, radio, setViewportWidth, stubMatchMedia, textOf, until, useModelDom } from './model/testHelpers';

const env = useModelDom();
const text = (sel: string) => textOf(sel, env.target);
const kv = (label: string) => kvDd(label, env.target);

async function open(id: string) {
  router.route = parse(`#/models/${id}`);
  env.mount(() => <Model />);
  await until(() => env.target.querySelector('#pr .foot') && env.target.querySelector('#cm .cm-notes'), 'the evaluation');
}

describe('Model: what was evaluated', () => {
  it('names the dataset and the validation split, and the matrix its own thresholds apart from precision and recall', async () => {
    await open('m_fast_n');
    await until(() => text('#pr-title').includes('fasteners'), "the run's dataset");
    expect(env.target.querySelector('[role="note"][aria-label="Evaluation split"]')).toBeNull();
    expect(text('#pr-title .meta')).toBe('fasteners · validation split · IoU 0.5');

    const runDs = (await env.api.run((await env.api.model('m_fast_n')).run_id!)).config.dataset_id;
    const link = await until(() => kv('Evaluated on')?.querySelector('a'), 'the link');
    expect(link.getAttribute('href')).toBe(`#/datasets/${runDs}`);
    expect(text('#cm-title .meta')).toContain('conf 0.25 · IoU 0.45');
    expect(text('#cm .cm-notes')).toContain('conf 0.25, IoU 0.45');
    expect(text('#cm .cm-notes')).not.toContain('IoU 0.5,');
    const conf = (await env.api.modelEval('m_fast_n')).best_f1_conf!;
    expect(text('#cm .how-body')).toContain(`conf ${conf.toFixed(2)} (best F1), IoU 0.50`);
  });

  it('says once that a train-only dataset was evaluated on its training split, and never calls it validation', async () => {
    await open('m_mini_n');
    expect(qa('[role="note"][aria-label="Evaluation split"]', env.target)).toHaveLength(1);
    expect(q('section.kpis', env.target).getAttribute('aria-label')).toBe('Metrics stored with the file');
    expect(text('#pr-title .meta')).toBe('fasteners-mini · training split · IoU 0.5');
    expect(text('#pr .foot')).toContain('24 training images of fasteners-mini');
    expect(kv('Evaluated on')?.querySelector('a')?.getAttribute('href')).toContain('/datasets/ds_fasteners_mini');
    expect(qa('#details .col', env.target)).toHaveLength(3);
    const labels = qa('#details .kv dt', env.target).map((d) => d.textContent);
    expect(labels).toContain('Reference latency');
    expect(labels).not.toContain('Architecture latency');
    expect(env.target.textContent).not.toMatch(/validation (images of|split of|metrics)/i);
  });

  it("never labels an imported file's curves with the AP50 stored in the file", async () => {
    const real = env.api.modelEval.bind(env.api);
    env.api.modelEval = async (id: string) => {
      const e = await real(id);
      return { ...e, pr: e.pr.map((c) => ({ ...c, ap50: 0 })), per_class: e.per_class.map((c) => ({ ...c, map50: 0 })) };
    };
    await open('m_mini_n');
    expect((await env.api.model('m_mini_n')).metrics!.map50).toBeGreaterThan(0);
    const all = qa('#pr .item', env.target).find((i) => i.textContent?.includes('All classes'));
    expect(all?.querySelector('.num')?.textContent).toBe(metric(0));
  });

  it("keeps an older server's evaluation honest: the run's dataset, the split and the matrix's thresholds not reported", async () => {
    const real = env.api.modelEval.bind(env.api);
    env.api.modelEval = async (id: string) => {
      const { dataset_id, dataset_name, split, split_fallback, confusion_conf, confusion_iou, ...old } = await real(id);
      void [dataset_id, dataset_name, split, split_fallback, confusion_conf, confusion_iou];
      return old as ModelEval;
    };
    await open('m_fast_n');
    await until(() => text('#pr-title .meta') === 'fasteners · IoU 0.5', "the run's dataset");
    expect(env.target.querySelector('[role="note"][aria-label="Evaluation split"]')).toBeNull();
    expect(text('#pr .foot')).not.toContain('validation');
    expect(text('#cm .cm-notes')).toContain('does not report');
    expect(text('#cm .cm-notes')).not.toContain('conf 0.25');
  });

  it("names a run's removed dataset without linking to it", async () => {
    const real = env.api.modelEval.bind(env.api);
    env.api.modelEval = async (id: string) => ({ ...(await real(id)), dataset_id: 'ds_gone', dataset_name: 'fasteners-old' });
    env.api.dataset = async () => { throw new ApiError(404, 'dataset_not_found', 'No dataset with id ds_gone.'); };
    await open('m_fast_n');
    const dd = await until(() => kv('Evaluated on'), 'Evaluated on');
    await until(() => dd.textContent?.includes('fasteners-old'), 'the evaluated dataset');
    expect(dd.querySelector('a')).toBeNull();
  });

  it('stops linking the evaluated dataset when it is removed while the page is open', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await open('m_fast_n');
    const evald = await until(() => kv('Evaluated on')?.querySelector('a[href^="#/datasets/"]'), 'the link');
    const name = evald.textContent;
    await until(() => kv('Source')?.querySelector('a[href^="#/datasets/"]'), "the run's dataset link");
    const dsId = (await env.api.run((await env.api.model('m_fast_n')).run_id!)).config.dataset_id;
    await env.api.deleteDataset(dsId);
    await vi.advanceTimersByTimeAsync(5000);
    await until(() => !kv('Evaluated on')?.querySelector('a') && !kv('Source')?.querySelector('a[href^="#/datasets/"]'), 'no dataset link');
    expect(kv('Evaluated on')?.textContent).toContain(name);
  });

  it('keeps both dataset links through a datasets read that fails', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const real = env.api.datasets.bind(env.api);
    let failing = false;
    let reads = 0;
    env.api.datasets = async () => {
      reads++;
      if (failing) throw new ApiError(503, 'unavailable', 'The server is busy.');
      return real();
    };
    await open('m_fast_n');
    const links = () => !!kv('Evaluated on')?.querySelector('a[href^="#/datasets/"]') && !!kv('Source')?.querySelector('a[href^="#/datasets/"]');
    await until(links, 'both links');
    failing = true;
    const before = reads;
    await vi.advanceTimersByTimeAsync(5000);
    await until(() => reads > before, 'the failing poll');
    await vi.advanceTimersByTimeAsync(0);
    flushSync();
    expect(links()).toBe(true);
  });
});

describe('Model: no dataset named', () => {
  it.each([
    ['unmatched imported model', 'm_coco_s', true, () => !!env.target.querySelector('.empty')],
    ['not-found model', 'm_gone', false, () => !!env.target.textContent?.includes('Model not found')],
  ] as const)('reads no datasets list for %s', async (_, modelId, failEval, ready) => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    if (failEval) {
      env.api.modelEval = async () => { throw new ApiError(404, 'no_matching_dataset', "no registered dataset has this model's 80 classes", 'register a dataset'); };
    }
    const reads = vi.spyOn(env.api, 'datasets');
    router.route = parse(`#/models/${modelId}`);
    env.mount(() => <Model />);
    await until(ready, 'settled state');
    await vi.advanceTimersByTimeAsync(15_000);
    expect(reads).not.toHaveBeenCalled();
  });
});

describe('Model: how long it trained', () => {
  function runAt(api: MockApi, status: 'stopped' | 'failed', epoch: number, epochs: number | null) {
    const realRun = api.run.bind(api);
    api.run = async (id: string) => ({ ...(await realRun(id)), status, epoch });
    const realMetrics = api.runMetrics.bind(api);
    api.runMetrics = async (id, s, every) => {
      if (epochs === null) throw new ApiError(500, 'internal', 'boom');
      const h = await realMetrics(id, s, every);
      return { ...h, epochs: h.epochs.slice(0, epochs) };
    };
  }

  it('says how many of the planned epochs a stopped run finished, from its checkpoint-backed epoch over a lagging history', async () => {
    const tw = (await env.api.model('m_fast_n')).trained_with!;
    runAt(env.api, 'stopped', 3, 2);
    await open('m_fast_n');
    const shown = await until(() => text('#model-trained-for dd').includes(' of ') && text('#model-trained-for dd'), 'the epochs trained');
    expect(shown).toBe(`3 of ${tw.epochs.toLocaleString('en-US')} epochs at ${tw.imgsz} px`);
  });

  it('labels the plan as planned when a failed run’s history does not load, or its epoch is past the history', async () => {
    const tw = (await env.api.model('m_fast_n')).trained_with!;
    const planned = `${tw.epochs.toLocaleString('en-US')} epochs planned at ${tw.imgsz} px`;
    for (const [epoch, epochs] of [[2, null], [3, 2]] as const) {
      const fresh = new MockApi('normal', 0);
      hub.api = fresh;
      runAt(fresh, 'failed', epoch, epochs);
      await open('m_fast_n');
      await until(() => text('#pr-title').includes('fasteners'), "the run's dataset");
      expect(text('#model-trained-for dd')).toBe(planned);
      env.unmount();
    }
  });
});

describe('Model: evaluation errors, phone layout, and imported files', () => {
  it('shows recovery guidance with Retry when the dataset folder is gone', async () => {
    env.api.modelEval = () =>
      Promise.reject(new ApiError(
        404,
        'path_not_found',
        "the folder of dataset 'fasteners' this model trained on is gone: 'D:/data/fasteners' does not exist",
        'move the folder back (the model page evaluates it again), or validate it on another registered dataset with POST /api/val',
        'GET /api/models/m_fast_n/eval',
      ));
    router.route = parse('#/models/m_fast_n');
    env.mount(() => <Model />);
    const box = await until(() => qa('#pr *', env.target).find((n) => n.textContent?.includes('Retry')) && env.target.querySelector('#pr'), 'the error');
    const shown = box.textContent?.replace(/\s+/g, ' ') ?? '';
    expect(shown).toContain('is gone');
    expect(shown).toContain('Move the dataset’s folder back where it was, then Retry.');
  });

  it('puts the section picker first on a phone and opens every section on one folded line', async () => {
    setViewportWidth(env, 390);
    router.route = parse('#/models/m_fast_n');
    env.mount(() => <Model />);
    await until(() => env.target.querySelector('.phone-pick [role="tab"]'), 'the section picker');
    const panel = q('#model-sec-panel', env.target);
    const kpi = q('section.kpi-grid', env.target);
    expect(panel.contains(kpi)).toBe(true);
    expect(panel.firstElementChild).toBe(kpi);
    expect(env.target.querySelector('section.kpis')).toBeNull();
    expect(qa('.kg-cell', kpi)).toHaveLength(0);
    expect(kpi.querySelector('.kpi-line')).not.toBeNull();

    click(q<HTMLButtonElement>('#model-sec-classes', env.target));
    const line = q<HTMLButtonElement>('section.kpi-grid .kpi-line', env.target);
    expect(line.getAttribute('aria-expanded')).toBe('false');
    expect(qa('section.kpi-grid .kg-cell', env.target)).toHaveLength(0);
    click(line);
    expect(line.getAttribute('aria-expanded')).toBe('true');
    expect(qa('section.kpi-grid .kg-cell', env.target)).toHaveLength(4);
  });

  it('says a model with no matching dataset is not evaluated, with no Retry and no class dump', async () => {
    env.api.modelEval = async () => {
      throw new ApiError(404, 'no_matching_dataset', "no registered dataset has this model's 80 classes (person, bicycle, car, motorcycle, …)", 'register a dataset');
    };
    router.route = parse('#/models/m_coco_s');
    env.mount(() => <Model />);
    await until(() => text('#pr-title').length && env.target.querySelector('.empty'), 'the empty state');
    const panel = q('.empty', env.target).textContent!;
    expect(panel).toContain('Not evaluated');
    expect(panel).toContain('80 classes');
    expect(panel).not.toContain('person');
    expect(qa('button', env.target).some((b) => b.textContent?.trim() === 'Retry')).toBe(false);
    expect(env.target.textContent).toContain('Not evaluated: no registered dataset has its classes');
    expect(env.target.textContent).not.toContain('split not reported');
  });

  it("does not give an imported file's stored metrics the curves' dataset and split", async () => {
    await open('m_mini_n');
    const strip = q('section.kpis', env.target);
    expect(strip.getAttribute('aria-label')).toBe('Metrics stored with the file');
    click(q<HTMLButtonElement>('.k-help button, button.k-help, .k-help', strip));
    const help = await until(() => env.target.querySelector('#metric-help'), 'the help');
    expect(help.textContent).toContain('Not recorded: these numbers came with the file');
    expect(help.textContent).toContain("this server's own evaluation, on fasteners-mini · training split");
  });
});

describe('Model: one look (design/UNIFIED.md §4 Model)', () => {
  it('opens on a strip of five tiles, embeds the per-class table in Curves, and toggles matrix share/counts', async () => {
    await open('m_fast_n');
    const tiles = qa('section.kpis .kpi', env.target);
    expect(tiles.map((t) => t.querySelector('.k-label')?.textContent?.trim())).toEqual(['mAP50-95', 'mAP50', 'Precision / Recall', 'Parameters', 'File size']);
    expect(tiles[0]!.classList.contains('hero')).toBe(true);
    const m = await env.api.model('m_fast_n');
    expect(tiles[2]!.querySelector('.k-value')?.textContent?.replace(/\s+/g, ' ').trim()).toBe(`${metric(m.metrics!.precision)} / ${metric(m.metrics!.recall)}`);
    expect(tiles[3]!.querySelector('.k-value .unit')?.textContent?.trim()).toBe('M');
    expect(tiles[3]!.querySelector('.k-sub')?.textContent).toContain('GFLOPs');
    expect(tiles[4]!.querySelector('.k-value .unit')?.textContent?.trim()).toBe('MiB');
    expect(tiles[4]!.querySelector('.k-sub')?.textContent).toContain('.folo');
    await until(() => tiles[0]!.querySelector('.k-sub')?.textContent?.includes('fasteners · val'), 'the headline caption');

    expect(env.target.querySelector('#per-class')).toBeNull();
    expect(qa('#pr tbody button.cls', env.target)).toHaveLength(8);
    expect(env.target.querySelector('#pr button.trace')).not.toBeNull();
    expect(env.target.querySelector('.d-line')).toBeNull();
    expect(text('#details-title')).toBe('Details');
    const terms = qa('#details dt', env.target).map((d) => d.textContent?.trim());
    for (const t of ['Architecture', 'Input size', 'Parameters', 'Head', 'File size', 'Classes', 'Source', 'Evaluated on', 'Model id', 'Created']) expect(terms).toContain(t);
    const [pr, cm, details] = ['#pr', '#cm', '#details'].map((s) => q(s, env.target));
    expect(pr!.compareDocumentPosition(cm!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(cm!.compareDocumentPosition(details!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    const ev = await env.api.modelEval('m_fast_n');
    const cell = () => q<HTMLElement>('#cm .cell[data-r="0"][data-c="0"]', env.target);
    const shade = cell().style.getPropertyValue('--s');
    const row = ev.confusion[0]!;
    expect(cell().querySelector('.v')?.textContent?.trim()).toBe(String(Math.round((row[0]! / row.reduce((a, b) => a + b, 0)) * 100)));
    expect(text('#cm-title .meta')).toContain('share of each true class');
    const counts = radio('Counts', q('#cm [role="radiogroup"][aria-label="Cell values"]', env.target));
    click(counts);
    expect(counts.getAttribute('aria-checked')).toBe('true');
    expect(cell().querySelector('.v')?.textContent?.trim()).toBe(String(row[0]));
    expect(cell().style.getPropertyValue('--s')).toBe(shade);
    expect(text('#cm-title .meta')).toContain('objects per true class');
  });
});

describe('Model: parallel provenance, transient errors, class list, and Fine-tune action', () => {
  it('fetches runMetrics, dataset, and parent model in parallel after resolving the run', async () => {
    const realRun = env.api.run.bind(env.api);
    const realMetrics = env.api.runMetrics.bind(env.api);
    const realDataset = env.api.dataset.bind(env.api);
    const realModel = env.api.model.bind(env.api);
    const parentId = 'm_mini_n';
    env.api.run = async (id: string) => ({ ...(await realRun(id)), config: { ...(await realRun(id)).config, weights: parentId } });

    const started: string[] = [];
    const holdMetrics = deferred();
    const holdDataset = deferred();
    const holdParent = deferred();
    env.api.runMetrics = async (id, s, every) => (started.push('metrics'), await holdMetrics.promise, realMetrics(id, s, every));
    env.api.dataset = async (id: string) => (started.push('dataset'), await holdDataset.promise, realDataset(id));
    env.api.model = async (id: string) => {
      if (id === parentId) { started.push('parent'); await holdParent.promise; }
      return realModel(id);
    };

    router.route = parse('#/models/m_fast_n');
    env.mount(() => <Model />);
    await until(() => started.length === 3, 'all three provenance calls started in parallel');
    expect(new Set(started)).toEqual(new Set(['metrics', 'dataset', 'parent']));

    holdMetrics.resolve();
    holdDataset.resolve();
    holdParent.resolve();
    await until(() => kv('Source')?.querySelector('a[href^="#/datasets/"]'), 'source dataset link populated');
    expect(text('#details')).toContain('fasteners-mini-n');
  });

  it('distinguishes 404 missing provenance from transient failures and exposes Retry on transient failures', async () => {
    const realDataset = env.api.dataset.bind(env.api);
    env.api.dataset = async () => { throw new ApiError(404, 'dataset_not_found', 'deleted'); };
    await open('m_fast_n');
    await until(() => kv('Source')?.textContent?.includes('fasteners-n'), 'source run resolved');
    expect(kv('Source')?.querySelector('a[href^="#/datasets/"]')).toBeNull();
    expect(env.target.querySelector('[data-provenance-error]')).toBeNull();

    env.unmount();
    let fail = true;
    env.api.dataset = async (id: string) => {
      if (fail) throw new ApiError(503, 'unavailable', 'busy');
      return realDataset(id);
    };
    await open('m_fast_n');
    const errBox = await until(() => env.target.querySelector('[data-provenance-error]'), 'transient provenance error');
    expect(errBox.textContent).toContain('Could not load source dataset.');
    expect(kv('Source')?.querySelector('a[href^="#/datasets/"]')).toBeNull();
    const retry = q<HTMLButtonElement>('button', errBox);
    expect(retry.textContent?.trim()).toBe('Retry');

    fail = false;
    click(retry);
    const dsLink = await until(() => !env.target.querySelector('[data-provenance-error]') && kv('Source')?.querySelector<HTMLAnchorElement>('a[href^="#/datasets/"]'), 'source dataset link recovered');
    expect(dsLink.getAttribute('href')).toBe('#/datasets/ds_fasteners');
  });

  it('turns +N more on >10-class models into a disclosure button while keeping the compact default', async () => {
    env.api.modelEval = async () => { throw new ApiError(404, 'no_matching_dataset', 'no match'); };
    router.route = parse('#/models/m_coco_s');
    env.mount(() => <Model />);
    const btn = await until(() => env.target.querySelector<HTMLButtonElement>('#model-classes button.more-classes'), 'classes disclosure');

    expect(qa('#model-classes .chip', env.target)).toHaveLength(10);
    expect([btn.textContent?.trim(), btn.getAttribute('aria-expanded'), btn.getAttribute('aria-controls')]).toEqual(['+70 more', 'false', 'model-classes-more']);

    click(btn);
    expect(qa('#model-classes .chip', env.target)).toHaveLength(80);
    expect(qa('#model-classes-more .chip', env.target)).toHaveLength(70);
    expect([btn.textContent?.trim(), btn.getAttribute('aria-expanded')]).toEqual(['Show fewer', 'true']);

    click(btn);
    expect(qa('#model-classes .chip', env.target)).toHaveLength(10);
    expect(env.target.querySelector('#model-classes-more')).toBeNull();
    expect([btn.textContent?.trim(), btn.getAttribute('aria-expanded')]).toEqual(['+70 more', 'false']);
  });

  it('offers Fine-tune for startable models (desktop and phone menu) and hides it for fused exports', async () => {
    await open('m_fast_n');
    expect(qa<HTMLAnchorElement>('a', env.target).find((a) => a.textContent?.trim() === 'Fine-tune')?.getAttribute('href')).toBe('#/runs/new?weights=m_fast_n');

    env.unmount();
    stubMatchMedia(env, (mq) => mq.includes('max-width'));
    router.route = parse('#/models/m_fast_n');
    env.mount(() => <Model />);
    const moreBtn = await until(() => env.target.querySelector<HTMLButtonElement>('button[aria-label="More model actions"]'), 'phone model actions menu');
    click(moreBtn);
    const menuLabels = qa('[role="menuitem"]').map((el) => el.textContent?.trim());
    expect(menuLabels).toContain('Fine-tune');
    expect(menuLabels).toContain('Export');

    env.unmount();
    stubMatchMedia(env, () => false);
    const origModel = env.api.model.bind(env.api);
    env.api.model = async (id: string) => ({ ...(await origModel(id)), fused: true });
    await open('m_fast_n');
    expect(qa<HTMLAnchorElement>('a', env.target).find((a) => a.textContent?.trim() === 'Fine-tune')).toBeUndefined();
  });
});
