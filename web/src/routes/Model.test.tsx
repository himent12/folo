// @vitest-environment happy-dom
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { ModelEval } from '$lib/api/types';
import { metric } from '$lib/format';
import Model from './Model';
import {
  btn,
  click,
  deferred,
  openRoute,
  q,
  qa,
  resetSubcase,
  setupHub,
  setViewportWidth,
  stubDialogEnv,
  stubMatchMedia,
  teardownRoute,
  textOf,
  tickFake,
  until,
} from './routeTestHarness.testing';

let api: MockApi;

beforeEach(() => { stubDialogEnv(); api = setupHub('normal'); });
afterEach(teardownRoute);

const kv = (t: HTMLElement, label: string) => qa('dt', t).find((d) => textOf(d) === label)?.nextElementSibling ?? null;
async function open(id: string, customApi?: MockApi, waitEval = true) {
  const res = openRoute(`/models/${id}`, () => <Model />, { api: customApi ?? api, syncHistory: false });
  if (waitEval) await until(() => q('#pr .foot', res.target) && q('#cm .cm-notes', res.target), 'the evaluation');
  return res;
}

describe('Model: evaluation provenance, live dataset links, and trained duration', () => {
  it('keeps Try available without recommending a cutoff when no detection was correct', async () => {
    const sample = await api.modelEval('m_fast_n'), model = await api.model('m_fast_n');
    api.model = async () => ({ ...model, metrics: { ...model.metrics!, precision: 0, recall: 0, best_f1_conf: 1 } });
    api.modelEval = async () => ({
      ...sample, best_f1_conf: 1,
      pr: sample.pr.map((c) => ({ ...c, ap50: 0, precision: c.precision.map(() => 0) })),
      per_class: sample.per_class.map((c) => ({ ...c, precision: 0, recall: 0, map50: 0, map50_95: 0 })),
    });
    const { target } = await open('m_fast_n');
    expect(textOf(q('#pr .no-threshold', target))).toContain('no useful confidence threshold');
    expect(q('[data-apply-playground]', target)).toBeNull();
    expect(textOf(target)).not.toContain('conf 1.00');
    expect(textOf(target)).toContain('No useful threshold');
    expect(q('a[href="#/playground?model=m_fast_n"]', target)).not.toBeNull();
  });

  it('reveals rare errors in the wide grid without changing the common columns', async () => {
    setViewportWidth(1440, 900);
    const { target } = await open('m_coco_s');
    const first = textOf(q('#cm .colhead', target));
    const other = q('#cm [data-r="12"][data-c="12"]', target)!;
    expect(other.getAttribute('aria-label')).toMatch(/Other predicted as Other: .* correct · [1-9][\d,]* confused with another grouped class/);
    const rows = qa<HTMLButtonElement>('#cm .rl-row', target);
    expect(rows.every((el) => !el.disabled)).toBe(true);
    click(rows.find((el) => textOf(el).includes('mouse'))!);
    await until(() => q('#cm .cell.pin', target), 'exact miss');
    expect(textOf(q('#cm .readout', target))).toMatch(/mouse missed:\s*110 of 240 \(46%\)/);
    expect(document.activeElement).toBe(q('#cm .cell.pin', target));
    expect(textOf(q('#cm .colhead', target))).toBe(first);
  });

  it('opens the exact missed class on phones and restores each list entry point', async () => {
    setViewportWidth(320, 640);
    const { target } = await open('m_coco_s', api, false);
    click(await until(() => q<HTMLButtonElement>('#model-sec-confusion', target), 'confusion tab'));
    const mouse = () => qa<HTMLButtonElement>('#cm .rk', target).find((el) => textOf(el).includes('mouse missed'));
    click(await until(mouse, 'ranked miss'));
    await until(() => q('#cm .cell.pin', target), 'exact miss');
    expect(textOf(q('#cm .readout', target))).toMatch(/mouse missed:\s*110 of 240 \(46%\)/);
    expect(document.activeElement).toBe(q('#cm .cell.pin', target));
    click(q<HTMLButtonElement>('#cm .to-list', target)!);
    await until(() => mouse() === document.activeElement, 'focus returned to ranked miss');
    click(q<HTMLButtonElement>('#cm .explore', target)!);
    await until(() => q('#cm .to-list', target) === document.activeElement, 'matrix controls');
    expect(q('#cm .cell.pin', target)).toBeNull();
    click(q<HTMLButtonElement>('#cm .to-list', target)!);
    await until(() => q('#cm .explore', target) === document.activeElement, 'focus returned to Explore');
  });

  it('names dataset/split/thresholds across val, train-only, imported, older-server, and removed datasets', async () => {
    const { target } = await open('m_fast_n');
    await until(() => textOf(q('#pr-title', target)).includes('fasteners'), "run's dataset");
    const runDs = (await api.run((await api.model('m_fast_n')).run_id!)).config.dataset_id;
    const cmNotes = textOf(q('#cm .cm-notes', target));
    expect([
      q('[role="note"][aria-label="Evaluation split"]', target),
      textOf(q('#pr-title .meta', target)),
      (await until(() => q('a', kv(target, 'Evaluated on')!), 'link')).getAttribute('href'),
      textOf(q('#cm-title .meta', target)).includes('conf 0.25 · IoU 0.45'),
      cmNotes.includes('conf 0.25, IoU 0.45'),
      cmNotes.includes('IoU 0.5,'),
      textOf(q('#cm .how-body', target)).includes(`conf ${(await api.modelEval('m_fast_n')).best_f1_conf!.toFixed(2)} (best F1), IoU 0.50`),
    ]).toEqual([null, 'fasteners · validation split · IoU 0.5', `#/datasets/${runDs}`, true, true, false, true]);

    // Train-only dataset & imported stored-metrics help.
    const { target: tMini } = await open('m_mini_n');
    const strip = q('section.kpis', tMini)!;
    const labels = qa('#details .kv dt', tMini).map((d) => d.textContent);
    expect([
      qa('[role="note"][aria-label="Evaluation split"]', tMini).length,
      strip.getAttribute('aria-label'),
      textOf(q('#pr-title .meta', tMini)),
      textOf(q('#pr .foot', tMini)).includes('24 training images of fasteners-mini'),
      q('a', kv(tMini, 'Evaluated on')!)?.getAttribute('href')?.includes('/datasets/ds_fasteners_mini'),
      qa('#details .col', tMini).length,
      labels.includes('Reference latency'),
      labels.includes('Architecture latency'),
      /validation (images of|split of|metrics)/i.test(tMini.textContent ?? ''),
    ]).toEqual([1, 'Metrics stored with the file', 'fasteners-mini · training split · IoU 0.5', true, true, 3, true, false, false]);
    click(q<HTMLButtonElement>('.k-help button, button.k-help, .k-help', strip)!);
    const help = await until(() => q('#metric-help', tMini), 'metric help');
    expect([help.textContent?.includes('Not recorded: these numbers came with the file'), help.textContent?.includes("this server's own evaluation, on fasteners-mini · training split")]).toEqual([true, true]);

    // Imported file curves never borrow stored AP50.
    const apiZero = new MockApi('normal', 0);
    const realEv = apiZero.modelEval.bind(apiZero);
    apiZero.modelEval = async (id: string) => {
      const e = await realEv(id);
      return { ...e, pr: e.pr.map((c) => ({ ...c, ap50: 0 })), per_class: e.per_class.map((c) => ({ ...c, map50: 0 })) };
    };
    const { target: tZero } = await open('m_mini_n', apiZero);
    expect([(await apiZero.model('m_mini_n')).metrics!.map50 > 0, qa('#pr .item', tZero).find((i) => i.textContent?.includes('All classes'))?.querySelector('.num')?.textContent]).toEqual([true, metric(0)]);

    // Older server omitting split/thresholds + removed evaluated dataset named without linking.
    const apiOld = new MockApi('normal', 0);
    const realOld = apiOld.modelEval.bind(apiOld);
    apiOld.modelEval = async (id: string) => {
      const { dataset_id, dataset_name, split, split_fallback, confusion_conf, confusion_iou, ...old } = await realOld(id);
      void [dataset_id, dataset_name, split, split_fallback, confusion_conf, confusion_iou];
      return old as ModelEval;
    };
    const { target: tOld } = await open('m_fast_n', apiOld);
    await until(() => textOf(q('#pr-title .meta', tOld)) === 'fasteners · IoU 0.5', "run's dataset");
    expect([
      q('[role="note"][aria-label="Evaluation split"]', tOld),
      textOf(q('#pr .foot', tOld)).includes('validation'),
      textOf(q('#cm .cm-notes', tOld)).includes('does not report'),
      textOf(q('#cm .cm-notes', tOld)).includes('conf 0.25'),
    ]).toEqual([null, false, true, false]);

    const apiGone = new MockApi('normal', 0);
    const realGone = apiGone.modelEval.bind(apiGone);
    apiGone.modelEval = async (id: string) => ({ ...(await realGone(id)), dataset_id: 'ds_gone', dataset_name: 'fasteners-old' });
    apiGone.dataset = async () => { throw new ApiError(404, 'dataset_not_found', 'No dataset with id ds_gone.'); };
    const { target: tGone } = await open('m_fast_n', apiGone);
    const dd = await until(() => (kv(tGone, 'Evaluated on')?.textContent?.includes('fasteners-old') ? kv(tGone, 'Evaluated on') : null), 'Evaluated on');
    expect(q('a', dd)).toBeNull();
  });

  it('unlinks removed datasets live, survives transient 503 polls, skips datasets reads when unnamed, and distinguishes stopped vs failed epochs', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { target } = await open('m_fast_n');
    const name = (await until(() => q('a[href^="#/datasets/"]', kv(target, 'Evaluated on')!), 'eval link')).textContent;
    await until(() => q('a[href^="#/datasets/"]', kv(target, 'Source')!), 'source link');
    await api.deleteDataset((await api.run((await api.model('m_fast_n')).run_id!)).config.dataset_id);
    await tickFake(5000);
    await until(() => !q('a', kv(target, 'Evaluated on')!) && !q('a[href^="#/datasets/"]', kv(target, 'Source')!), 'unlinked');
    expect(kv(target, 'Evaluated on')?.textContent).toContain(name);

    const api503 = new MockApi('normal', 0);
    const realDs = api503.datasets.bind(api503);
    let [failing, reads] = [false, 0];
    api503.datasets = async () => (reads++, failing ? Promise.reject(new ApiError(503, 'unavailable', 'The server is busy.')) : realDs());
    const { target: t503 } = await open('m_fast_n', api503);
    const bothLinks = () => !!q('a[href^="#/datasets/"]', kv(t503, 'Evaluated on')!) && !!q('a[href^="#/datasets/"]', kv(t503, 'Source')!);
    await until(bothLinks, 'both links');
    failing = true;
    const before = reads;
    await tickFake(5000);
    await until(() => reads > before, 'failing poll');
    await tickFake();
    expect(bothLinks()).toBe(true);

    for (const [modelId, failEval, ready] of [
      ['m_coco_s', true, (t: HTMLElement) => !!q('.empty', t)],
      ['m_gone', false, (t: HTMLElement) => !!t.textContent?.includes('Model not found')],
    ] as const) {
      const a2 = new MockApi('normal', 0);
      if (failEval) a2.modelEval = async () => { throw new ApiError(404, 'no_matching_dataset', "no registered dataset has this model's 80 classes", 'register a dataset'); };
      const dsSpy = vi.spyOn(a2, 'datasets');
      const { target: tSkip } = await open(modelId, a2, false);
      await until(() => ready(tSkip), modelId);
      await tickFake(15_000);
      expect(dsSpy).not.toHaveBeenCalled();
    }

    resetSubcase();
    stubDialogEnv();
    const runAt = (a: MockApi, status: 'stopped' | 'failed', epoch: number, epochs: number | null) => {
      const [realRun, realMetrics] = [a.run.bind(a), a.runMetrics.bind(a)];
      a.run = async (id: string) => ({ ...(await realRun(id)), status, epoch });
      a.runMetrics = async (id, s, every) => {
        if (epochs === null) throw new ApiError(500, 'internal', 'boom');
        const h = await realMetrics(id, s, every);
        return { ...h, epochs: h.epochs.slice(0, epochs) };
      };
    };
    const tw = (await api.model('m_fast_n')).trained_with!;
    const aStop = new MockApi('normal', 0);
    runAt(aStop, 'stopped', 3, 2);
    const { target: tStop } = await open('m_fast_n', aStop);
    expect(await until(() => textOf(q('#model-trained-for dd', tStop)).includes(' of ') && textOf(q('#model-trained-for dd', tStop)), 'epochs trained')).toBe(
      `3 of ${tw.epochs.toLocaleString('en-US')} epochs at ${tw.imgsz} px`,
    );
    const planned = `${tw.epochs.toLocaleString('en-US')} epochs planned at ${tw.imgsz} px`;
    for (const [epoch, epochs] of [[2, null], [3, 2]] as const) {
      const fresh = new MockApi('normal', 0);
      runAt(fresh, 'failed', epoch, epochs);
      const { target: tFail } = await open('m_fast_n', fresh);
      await until(() => textOf(q('#pr-title', tFail)).includes('fasteners'), "run's dataset");
      expect(textOf(q('#model-trained-for dd', tFail))).toBe(planned);
    }
  });
});

describe('Model: errors, phone/desktop UNIFIED layout, provenance, and Fine-tune', () => {
  it('handles missing folder & unmatched 80-class eval, phone folded KPIs, desktop 5-KPI + matrix share/counts, provenance, and Fine-tune', async () => {
    const apiMiss = new MockApi('normal', 0);
    apiMiss.modelEval = () => Promise.reject(new ApiError(404, 'path_not_found', "the folder of dataset 'fasteners' this model trained on is gone: 'D:/data/fasteners' does not exist", 'move the folder back', 'GET /api/models/m_fast_n/eval'));
    const { target: tMiss } = await open('m_fast_n', apiMiss, false);
    const box = await until(() => qa('#pr *', tMiss).find((n) => n.textContent?.includes('Retry')) && q('#pr', tMiss), 'error');
    expect([textOf(box).includes('is gone'), textOf(box).includes('Move the dataset’s folder back where it was, then Retry.')]).toEqual([true, true]);

    const apiCoco = new MockApi('normal', 0);
    apiCoco.modelEval = async () => { throw new ApiError(404, 'no_matching_dataset', "no registered dataset has this model's 80 classes (person, bicycle, car, motorcycle, …)", 'register a dataset'); };
    const { target: tCoco } = await open('m_coco_s', apiCoco, false);
    const moreBtn = await until(() => textOf(q('#pr-title', tCoco)).length > 0 && q('.empty', tCoco) && q<HTMLButtonElement>('#model-classes button.more-classes', tCoco), 'coco empty');
    const panel = q('.empty', tCoco)!.textContent!;
    expect([
      panel.includes('Not evaluated'), panel.includes('80 classes'), panel.includes('person'),
      qa('button', tCoco).some((b) => b.textContent?.trim() === 'Retry'),
      tCoco.textContent?.includes('Not evaluated: no registered dataset has its classes'),
      tCoco.textContent?.includes('split not reported'),
      qa('#model-classes .chip', tCoco).length, moreBtn.textContent?.trim(), moreBtn.getAttribute('aria-expanded'), moreBtn.getAttribute('aria-controls'),
    ]).toEqual([true, true, false, false, true, false, 10, '+70 more', 'false', 'model-classes-more']);
    click(moreBtn);
    expect([qa('#model-classes .chip', tCoco).length, qa('#model-classes-more .chip', tCoco).length, moreBtn.textContent?.trim(), moreBtn.getAttribute('aria-expanded')]).toEqual([80, 70, 'Show fewer', 'true']);
    click(moreBtn);
    expect([qa('#model-classes .chip', tCoco).length, q('#model-classes-more', tCoco), moreBtn.textContent?.trim(), moreBtn.getAttribute('aria-expanded')]).toEqual([10, null, '+70 more', 'false']);

    // Phone folded KPI line.
    setViewportWidth(390);
    const { target: tP } = await open('m_fast_n', api, false);
    await until(() => q('.phone-pick [role="tab"]', tP), 'section picker');
    const [secPanel, kpi] = [q('#model-sec-panel', tP), q('section.kpi-grid', tP)];
    expect(secPanel).not.toBeNull();
    expect(kpi).not.toBeNull();
    expect([secPanel!.contains(kpi!), q('section.kpis', tP), qa('.kg-cell', kpi!).length, Boolean(q('.kpi-line', kpi!))]).toEqual([true, null, 0, true]);
    expect(secPanel!.firstElementChild).toBe(kpi);
    click(q<HTMLButtonElement>('#model-sec-classes', tP)!);
    const line = q<HTMLButtonElement>('section.kpi-grid .kpi-line', tP)!;
    expect([line.getAttribute('aria-expanded'), qa('section.kpi-grid .kg-cell', tP).length]).toEqual(['false', 0]);
    click(line);
    expect([line.getAttribute('aria-expanded'), qa('section.kpi-grid .kg-cell', tP).length]).toEqual(['true', 4]);

    // Desktop UNIFIED §4 layout, 5 KPI tiles, embedded per-class table, and matrix share/counts toggle.
    setViewportWidth(1440);
    const { target: tD } = await open('m_fast_n');
    const tiles = qa('section.kpis .kpi', tD);
    const m = await api.model('m_fast_n');
    expect([
      tiles.map((t) => q('.k-label', t)?.textContent?.trim()),
      tiles[0]!.classList.contains('hero'),
      textOf(q('.k-value', tiles[2]!)),
      q('.k-value .unit', tiles[3]!)?.textContent?.trim(),
      q('.k-value .unit', tiles[4]!)?.textContent?.trim(),
      q('.k-sub', tiles[3]!)?.textContent?.includes('GFLOPs'),
      q('.k-sub', tiles[4]!)?.textContent?.includes('.folo'),
    ]).toEqual([['mAP50-95', 'mAP50', 'Precision / Recall', 'Parameters', 'File size'], true, `${metric(m.metrics!.precision)} / ${metric(m.metrics!.recall)}`, 'M', 'MiB', true, true]);
    await until(() => q('.k-sub', tiles[0]!)?.textContent?.includes('fasteners · val'), 'headline caption');
    expect([q('#per-class', tD), qa('#pr tbody button.cls', tD).length, Boolean(q('#pr button.trace', tD)), q('.d-line', tD), textOf(q('#details-title', tD))]).toEqual([null, 8, true, null, 'Details']);
    const terms = qa('#details dt', tD).map((d) => d.textContent?.trim());
    for (const term of ['Architecture', 'Input size', 'Parameters', 'Head', 'File size', 'Classes', 'Source', 'Evaluated on', 'Model id', 'Created']) expect(terms).toContain(term);
    const [pr, cm, details] = ['#pr', '#cm', '#details'].map((s) => q(s, tD)!);
    expect(pr!.compareDocumentPosition(cm!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(cm!.compareDocumentPosition(details!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    const ev = await api.modelEval('m_fast_n');
    const cell = () => q<HTMLElement>('#cm .cell[data-r="0"][data-c="0"]', tD)!;
    const shade = cell().style.getPropertyValue('--s');
    const row = ev.confusion[0]!;
    expect([q('.v', cell())?.textContent?.trim(), textOf(q('#cm-title .meta', tD)).includes('share of each true class')]).toEqual([
      String(Math.round((row[0]! / row.reduce((a, b) => a + b, 0)) * 100)), true,
    ]);
    const counts = btn(q('#cm [role="radiogroup"][aria-label="Cell values"]', tD)!, 'Counts', '[role="radio"]');
    click(counts);
    expect([counts.getAttribute('aria-checked'), q('.v', cell())?.textContent?.trim(), cell().style.getPropertyValue('--s'), textOf(q('#cm-title .meta', tD)).includes('objects per true class')]).toEqual([
      'true', String(row[0]), shade, true,
    ]);

    // Parallel provenance, 404 vs 503 Retry, and Fine-tune desktop/phone/fused gating.
    const pApi = new MockApi('normal', 0);
    const [rRun, rMetrics, rDs, rMod] = [pApi.run.bind(pApi), pApi.runMetrics.bind(pApi), pApi.dataset.bind(pApi), pApi.model.bind(pApi)];
    pApi.run = async (id: string) => ({ ...(await rRun(id)), config: { ...(await rRun(id)).config, weights: 'm_mini_n' } });
    const started: string[] = [];
    const [hM, hD, hP] = [deferred(), deferred(), deferred()];
    pApi.runMetrics = async (id, s, every) => (started.push('metrics'), await hM.promise, rMetrics(id, s, every));
    pApi.dataset = async (id: string) => (started.push('dataset'), await hD.promise, rDs(id));
    pApi.model = async (id: string) => { if (id === 'm_mini_n') { started.push('parent'); await hP.promise; } return rMod(id); };
    const { target: tPar } = await open('m_fast_n', pApi, false);
    await until(() => started.length === 3, 'parallel provenance');
    expect(new Set(started)).toEqual(new Set(['metrics', 'dataset', 'parent']));
    hM.resolve(); hD.resolve(); hP.resolve();
    await until(() => q('a[href^="#/datasets/"]', kv(tPar, 'Source')!), 'source dataset link');
    expect(textOf(q('#details', tPar))).toContain('fasteners-mini-n');

    const a404 = new MockApi('normal', 0);
    a404.dataset = async () => { throw new ApiError(404, 'dataset_not_found', 'deleted'); };
    const { target: t404 } = await open('m_fast_n', a404);
    await until(() => kv(t404, 'Source')?.textContent?.includes('fasteners-n'), 'source run');
    expect([q('a[href^="#/datasets/"]', kv(t404, 'Source')!), q('[data-provenance-error]', t404)]).toEqual([null, null]);

    const a503 = new MockApi('normal', 0);
    const real503Ds = a503.dataset.bind(a503);
    let fail = true;
    a503.dataset = async (id: string) => (fail ? Promise.reject(new ApiError(503, 'unavailable', 'busy')) : real503Ds(id));
    const { target: t503 } = await open('m_fast_n', a503);
    const errBox = await until(() => q('[data-provenance-error]', t503), 'provenance error');
    const retry = q<HTMLButtonElement>('button', errBox)!;
    expect([errBox.textContent?.includes('Could not load source dataset.'), retry.textContent?.trim()]).toEqual([true, 'Retry']);
    expect(kv(t503, 'Source')?.querySelector('a[href^="#/datasets/"]')).toBeNull();
    fail = false; click(retry);
    const dsLink = await until(() => !q('[data-provenance-error]', t503) && q<HTMLAnchorElement>('a[href^="#/datasets/"]', kv(t503, 'Source')!), 'recovered link');
    expect([dsLink.getAttribute('href'), qa<HTMLAnchorElement>('a', t503).find((a) => a.textContent?.trim() === 'Fine-tune')?.getAttribute('href')]).toEqual([
      '#/datasets/ds_fasteners', '#/runs/new?weights=m_fast_n',
    ]);

    const media = stubMatchMedia((mq) => mq.includes('max-width'));
    const { target: tPhone } = await open('m_fast_n', api, false);
    click(await until(() => q<HTMLButtonElement>('button[aria-label="More model actions"]', tPhone), 'phone actions'));
    const menuLabels = qa('[role="menuitem"]').map((el) => el.textContent?.trim());
    expect([menuLabels.includes('Fine-tune'), menuLabels.includes('Export')]).toEqual([true, true]);

    media.setMatcher(() => false);
    const aFused = new MockApi('normal', 0);
    const origM = aFused.model.bind(aFused);
    aFused.model = async (id: string) => ({ ...(await origM(id)), fused: true });
    const { target: tFused } = await open('m_fast_n', aFused);
    expect(qa<HTMLAnchorElement>('a', tFused).find((a) => a.textContent?.trim() === 'Fine-tune')).toBeUndefined();
    flushSync();
  });
});
