import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client';
import { MockApi } from '../api/mock/index';
import { catalog } from '../api/mock/benchCatalog';
import type { BenchEntry, BenchLabelPoint, BenchPlan, BenchPrediction } from '../api/types';
import { dominantAspect } from '$lib/ui/TileGrid';
import { checkPredictions, estimateBytes, ExternalSendError, PART_BYTES, parsePredictions, partsOf, recordBytes, sendExternal, type ExternalSender, type PredictionContext } from './external';
import { isAbortError, parseExternalPredictionsFile, type ExternalParseWorker } from './externalParse';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from './externalWorker';
import { containFit, edgeRoom, insetFit, placeBox } from './frame';
import { iou, matchImage } from './match';
import { clonePlan, defaultPlan, diffPlans, planError, planPasses, samePlan, setWeight, toggleCondition, toggleSeverity, weightError } from './plan';
import { axisScores, axisShares, conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from './score';

const extPlan: BenchPlan = { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }, { condition: 'jpeg', severities: [5], weight: 1 }] };
const ctx: PredictionContext = { imageIds: ['1', '2'], classes: 3, plan: extPlan, catalog: ['haze', 'jpeg', 'low_light'], names: { haze: 'Haze', jpeg: 'JPEG compression', low_light: 'Low light' } };
const box = { class: 0, score: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 };
const clean = [{ image: '1', boxes: [box] }, { image: '2', boxes: [] }];
const rec = (image: string, condition: string | null, severity: number | null, n: number): BenchPrediction => ({
  image, ...(condition ? { condition, severity } : {}), boxes: Array.from({ length: n }, () => ({ ...box })),
});

class FakeWorker implements ExternalParseWorker {
  readonly posted: ExternalWorkerRequest[] = [];
  readonly responses: ExternalWorkerResponse[] = [];
  terminated = false;
  readonly listeners = { message: new Set<(ev: MessageEvent<ExternalWorkerResponse>) => void>(), error: new Set<(ev: Event) => void>(), messageerror: new Set<(ev: Event) => void>() };
  onPost?: (req: ExternalWorkerRequest, worker: FakeWorker) => void;
  postMessage(message: ExternalWorkerRequest) { this.posted.push(message); this.onPost?.(message, this); }
  terminate() { this.terminated = true; }
  addEventListener(type: 'message' | 'error' | 'messageerror', listener: (ev: never) => void) { (this.listeners[type] as Set<unknown>).add(listener); }
  removeEventListener(type: 'message' | 'error' | 'messageerror', listener: (ev: never) => void) { (this.listeners[type] as Set<unknown>).delete(listener); }
  emitMessage(data: ExternalWorkerResponse) { this.responses.push(data); for (const fn of [...this.listeners.message]) fn({ data } as MessageEvent<ExternalWorkerResponse>); }
  emitError(type: 'error' | 'messageerror' = 'error') { const ev = new Event(type, { cancelable: true }); for (const fn of [...this.listeners[type]]) fn(ev); return ev; }
}
const attachRealHandler = (w: FakeWorker, only?: ExternalWorkerRequest['type']) => {
  const h = createExternalWorkerHandler();
  w.onPost = (req, wk) => { if (!only || req.type === only) void dispatchExternalWorkerMessage({ postMessage: (res) => wk.emitMessage(res) }, h, req); };
  return w;
};

describe('external predictions validation, upload & worker parsing', () => {
  it('validates server-parity rules, deduplicates repeats, and partitions/uploads with retries and cleanup', async () => {
    expect([parsePredictions('{"predictions":[{"image":"1","boxes":[]}]}'), parsePredictions('[]')]).toEqual([{ records: [{ image: '1', boxes: [] }] }, { records: [] }]);
    expect([parsePredictions('{"boxes":[]}'), parsePredictions('{nope')]).toEqual([{ error: expect.stringMatching(/"predictions" array/) }, { error: expect.stringMatching(/^The file is not JSON/) }]);
    expect(checkPredictions(clean, ctx)).toMatchObject({ ok: true, summary: { images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true } });

    const err = (records: unknown[]) => { const res = checkPredictions(records, ctx); return res.ok ? null : res.error; };
    for (const [records, expected] of [
      [[], /no records/], [[...clean, { image: '9', boxes: [] }], /no image "9"/], [[{ image: '1', boxes: [{ ...box, class: 3 }] }], /from 0 to 2/],
      [[{ image: '1', boxes: [{ ...box, score: 2 }] }], /between 0 and 1/], [[{ image: '1', boxes: [{ ...box, x2: 1e39 }] }], /must be numbers/],
      [[{ image: '1', boxes: [{ ...box, x1: box.x2 + 1 }] }], /is less than/], [[...clean, { image: '1', boxes: [] }], /answered twice/],
      [[...clean, { image: '1', condition: 'rain', severity: 1, boxes: [] }], /unknown condition/], [[...clean, { image: '1', condition: 'low_light', severity: 1, boxes: [] }], /not in this benchmark/],
      [[...clean, { image: '1', condition: 'haze', severity: 2, boxes: [] }], /severities 1, 3, not 2/], [[clean[0]], /Image "2"/],
      [[rec('1', null, null, 1001), clean[1]], /1,001 boxes/],
    ] as Array<[unknown[], RegExp]>) expect(err(records)).toMatch(expected);

    const { class: cls, score, ...corners } = box;
    expect([
      checkPredictions([...clean, { image: '1', boxes: [{ ...corners, score, class: cls, note: 'x' }] }], ctx).ok,
      checkPredictions([...clean, { image: '1', boxes: [{ ...box, x1: box.x1 + 1e-9 }] }], ctx).ok,
      checkPredictions([...clean, { image: '1', boxes: [{ ...box, score: 0.5 }] }], ctx).ok,
      checkPredictions([...clean, { image: '1', boxes: [{ ...box, score: 0.5 }] }], { ...ctx, scored: false }).ok,
      checkPredictions([{ image: '1', boxes: [{ ...box, x1: 0 }] }, clean[1], { image: '1', boxes: [{ ...box, x1: -0 }] }], ctx).ok,
    ]).toEqual([true, true, false, true, false]);

    const all = [...['2', '1'].map((i) => rec(i, 'jpeg', 5, 3)), ...['1', '2'].map((i) => rec(i, null, null, 3)), ...['1', '2'].flatMap((i) => [3, 1].map((s) => rec(i, 'haze', s, 3)))];
    const parts = partsOf(all, extPlan, 10_000_000);
    expect(parts.map((p) => p.map((r) => `${r.condition ?? '-'}${r.severity ?? ''}:${r.image}`))).toEqual([['-:1', '-:2'], ['haze1:1', 'haze1:2'], ['haze3:1', 'haze3:2'], ['jpeg5:2', 'jpeg5:1']]);
    const rp = partsOf(Array.from({ length: 300 }, (_, k) => rec(String(k), null, null, 300)), extPlan);
    expect([rp.length > 1, rp.every((p) => estimateBytes(p) <= PART_BYTES), recordBytes(all[0]!) > JSON.stringify(all[0]).length]).toEqual([true, true, true]);

    const body = { name: 'big', scored: true, predictions: all, plan: extPlan };
    const fake = (o: { failPart?: number; dropPart?: number[]; dropFinish?: boolean; hangPart?: number; failStop?: boolean } = {}) => {
      const calls: string[] = []; const entry = (status: BenchEntry['status']) => ({ id: 'be_x', status }) as BenchEntry;
      let n = 0, held: BenchEntry['status'] = 'running';
      const net = () => new ApiError(0, 'network', 'down');
      const api: ExternalSender = {
        start: async (b) => { const ext = b.contestant as { open?: boolean }; calls.push(ext.open ? 'start:open' : 'start'); return entry(ext.open ? 'running' : 'done'); },
        send: async (_, ps) => { calls.push(`send:${ps.length}`); if (++n === o.hangPart) return new Promise<BenchEntry>(() => {}); if (n === o.failPart) throw new ApiError(400, 'invalid_body', 'bad'); if (o.dropPart?.includes(n)) throw net(); return entry('running'); },
        finish: async () => { calls.push('finish'); if (held !== 'running') throw new ApiError(409, 'bench_entry_not_open', 'done'); held = 'done'; if (o.dropFinish) throw net(); return entry('done'); },
        get: async () => (calls.push('get'), entry(held)),
        stop: async () => { calls.push('stop'); if (o.failStop) throw net(); return entry('stopped'); },
        remove: async () => void calls.push('remove'),
      };
      return { api, calls };
    };
    const send200 = (api: ExternalSender, onProg: (p: { sent: number }) => void = () => {}, signal?: AbortSignal) => sendExternal(api, body, onProg, signal, 200);
    expect((await sendExternal(fake().api, body)).status).toBe('done');
    const prog: number[] = []; const lg = fake();
    expect([(await send200(lg.api, (p) => prog.push(p.sent))).status, lg.calls[0], lg.calls.at(-1), prog.at(-1)]).toEqual(['done', 'start:open', 'finish', all.length]);
    const once = fake({ dropPart: [2] }); expect((await send200(once.api)).status).toBe('done');
    const lost = fake({ dropFinish: true }); expect([(await send200(lost.api)).status, lost.calls.includes('stop')]).toEqual(['done', false]);
    const part = fake({ failPart: 2 }); await expect(send200(part.api)).rejects.toMatchObject({ left: null }); expect(part.calls.slice(-2)).toEqual(['stop', 'remove']);
    const e1 = (await send200(fake({ failPart: 1, failStop: true }).api).catch((e: unknown) => e)) as ExternalSendError;
    expect([e1 instanceof ExternalSendError, /stop and delete/.test(e1.left ?? '')]).toEqual([true, true]);
    const ctl = new AbortController(), hang = fake({ hangPart: 2 });
    await expect(send200(hang.api, (s) => s.sent > 0 && ctl.abort('User stopped'), ctl.signal)).rejects.toMatchObject({ cause: 'User stopped', left: null });
    expect(hang.calls.slice(-2)).toEqual(['stop', 'remove']);
  });

  it('offloads parsing to worker, streams bounded parts, handles abort/dispose/errors, and falls back to main thread', async () => {
    const validJson = JSON.stringify(clean), invalidJson = JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 9, score: 0.5, x1: 0, y1: 0, x2: 10, y2: 10 }] }] });
    const handler = createExternalWorkerHandler();
    expect(await handler({ type: 'parse', id: 1, file: new File([validJson], 'ok.json'), ctx, maxPartBytes: 200 })).toMatchObject({ type: 'parsed', ok: true, totalRecords: 2, partsCount: 2 });
    const replies: ExternalWorkerResponse[] = []; let first = true;
    await dispatchExternalWorkerMessage({ postMessage(res) { if (first) { first = false; throw new RangeError('stack'); } replies.push(res); } }, handler, { type: 'parse', id: 7, file: new File([validJson], 'ok.json'), ctx });
    expect(replies).toEqual([{ type: 'error', id: 7, kind: 'transport', message: 'stack' }]);

    const w1 = attachRealHandler(new FakeWorker());
    const r1 = await parseExternalPredictionsFile(new File([validJson], 'p.json'), ctx, { createWorker: () => w1, maxPartBytes: 200 });
    expect(r1.ok).toBe(true);
    if (r1.ok) {
      const sent: number[] = [];
      const sender: ExternalSender = { start: async () => ({ id: 'be_1', status: 'running' }) as BenchEntry, send: async (_id, ps) => (sent.push(ps.length), { id: 'be_1', status: 'running' } as BenchEntry), finish: async () => ({ id: 'be_1', status: 'done' }) as BenchEntry, get: async () => ({ id: 'be_1', status: 'done' }) as BenchEntry, stop: async () => ({ id: 'be_1', status: 'stopped' }) as BenchEntry, remove: async () => {} };
      expect([(await sendExternal(sender, { name: 'ext', scored: true, source: r1.session, plan: extPlan })).status, sent]).toEqual(['done', [1, 1]]);
      r1.session.dispose(); expect(w1.terminated).toBe(true);
      await expect(r1.session.getPart(0)).rejects.toThrow(/closed/);
    }
    const badW = attachRealHandler(new FakeWorker());
    expect([(await parseExternalPredictionsFile(new File([invalidJson], 'b.json'), ctx, { createWorker: () => badW })).ok, badW.terminated]).toEqual([false, true]);
    const wAbort = new FakeWorker(), ctl = new AbortController();
    const pAbort = parseExternalPredictionsFile(new File([validJson], 'h.json'), ctx, { signal: ctl.signal, createWorker: () => wAbort });
    ctl.abort(); await expect(pAbort).rejects.toSatisfy(isAbortError); expect(wAbort.terminated).toBe(true);
    const errW = new FakeWorker(); errW.onPost = (_r, w) => queueMicrotask(() => w.emitError('error'));
    for (const cw of [() => null, () => { throw new Error('CSP'); }, () => errW])
      expect((await parseExternalPredictionsFile(new File([validJson], 'p.json'), ctx, { createWorker: cw, yieldOnFallback: false })).ok).toBe(true);
    const readW = new FakeWorker(); readW.onPost = (req, w) => queueMicrotask(() => w.emitMessage({ type: 'error', id: req.id, kind: 'read' }));
    expect(await parseExternalPredictionsFile(new File([validJson], 'u.json'), ctx, { createWorker: () => readW })).toEqual({ ok: false, error: 'The file could not be read.' });
  });
});

describe('frame fit, matching, plan, and score definitions', () => {
  it('computes containFit/insetFit/edgeRoom, matches MockApi counts, diffs plans, and calculates scores', async () => {
    const f = containFit(216, 162, 640, 427)!, img = placeBox(f, { x1: 0, y1: 0, x2: 640, y2: 427 });
    expect([Math.round(img.width), img.top > 0, containFit(0, 100, 640, 480)]).toEqual([216, true, null]);
    expect(dominantAspect([{ width: 640, height: 427 }, { width: 640, height: 427 }, { width: 427, height: 640 }])).toBeCloseTo(1.5, 2);
    expect([dominantAspect([]), edgeRoom(containFit(216, 162, 640, 480)!, 216, 162, [{ x1: 0, y1: 0, x2: 640, y2: 480, reach: 2 }]), insetFit(216, 162, 640, 480, 0)]).toEqual([4 / 3, 2, containFit(216, 162, 640, 480)]);

    const b = (c: number, x1: number, y1: number, x2: number, y2: number, score?: number) => ({ class: c, x1, y1, x2, y2, ...(score === undefined ? {} : { score }) });
    expect([iou(b(0, 0, 0, 10, 10), b(0, 0, 0, 10, 10)), iou(b(0, 0, 0, 10, 10), b(0, 20, 20, 30, 30))]).toEqual([1, 0]);
    const m = matchImage([b(0, 0, 0, 10, 10), b(1, 50, 50, 60, 60)], [b(0, 1, 0, 11, 10, 0.4), b(0, 0, 0, 10, 10, 0.9), b(0, 50, 50, 60, 60, 0.8)]);
    expect([m.detections.map((d) => d.truth), m.missed, m.wrong]).toEqual([[null, 0, null], 1, 2]);
    const api = new MockApi('normal', 0);
    for (const im of (await api.benchEntryImages('bn_3c90', 'be_f101', { limit: 40 })).images) {
      const res = matchImage(im.image.boxes, im.detections);
      expect([res.missed, res.wrong]).toEqual([im.missed, im.wrong]);
    }

    const cat = catalog(), mkPlan = (conditions: BenchPlan['conditions']): BenchPlan => ({ conditions, rationale: null, designed_by: null });
    expect([planError(cat.default_plan, cat.conditions), Boolean(weightError(0)), weightError(10), planPasses(cat.default_plan)]).toEqual([null, true, null, 36]);
    for (const [conds, re] of [
      [[{ condition: 'rain', severities: [1], weight: 1 }], /unknown/i], [[{ condition: 'haze', severities: [], weight: 1 }], /at least one/],
      [[{ condition: 'haze', severities: [3, 1], weight: 1 }], /ascending/], [[{ condition: 'haze', severities: [1], weight: 11 }], /at most 10/],
    ] as Array<[BenchPlan['conditions'], RegExp]>) expect(planError(mkPlan(conds), cat.conditions)).toMatch(re);
    const tuned = setWeight(toggleSeverity(defaultPlan(cat), 'haze', 2), 'haze', 3);
    const back = toggleCondition(toggleCondition(tuned, 'haze', false, cat), 'haze', true, cat, tuned);
    expect([back.conditions.find((c) => c.condition === 'haze'), samePlan(cat.default_plan, clonePlan(cat.default_plan)), samePlan(cat.default_plan, tuned)]).toEqual([
      expect.objectContaining({ severities: [1, 2, 3, 5], weight: 3 }), true, false,
    ]);
    const d = diffPlans(mkPlan([{ condition: 'low_light', severities: [1, 3, 5], weight: 1 }, { condition: 'haze', severities: [1, 3, 5], weight: 1 }, { condition: 'jpeg', severities: [1, 3, 5], weight: 1 }]), mkPlan([{ condition: 'low_light', severities: [1, 3, 5], weight: 1 }, { condition: 'haze', severities: [2, 3, 4, 5], weight: 3 }, { condition: 'color_cast', severities: [1, 2, 3], weight: 3 }]), cat.conditions);
    expect([d.added.map((c) => c.condition), d.removed.map((c) => c.condition), d.changed.map((c) => [c.condition, c.parts])]).toEqual([['color_cast'], ['jpeg'], [['haze', ['severities', 'weight']]]]);

    expect([retention(0.3, 0.6), retention(0.7, 0.6), retention(0.2, 0), robustnessAxis([]), localizationAxis(0.75), readiness(0.5), readiness(0.25), readiness(0.249)]).toEqual([0.5, 1, 0, null, 0.5, 'ready', 'partial', 'not_ready']);
    expect(conditionRetention([{ retention: 1 }, { retention: 0.5 }, { retention: 0.3 }])).toBeCloseTo(0.6, 9);
    expect(robustnessAxis([{ weight: 3, retention: 0.5 }, { weight: 1, retention: 0.9 }])).toBeCloseTo(0.6, 9);
    expect(expectedCalibrationError([{ lo: 0.5, hi: 0.6, count: 30, confidence: 0.55, precision: 0.45 }, { lo: 0.9, hi: 1, count: 10, confidence: 0.95, precision: 0.95 }])).toBeCloseTo(0.075, 9);
    expect(histogramMeanIou([0, 0, 0, 0, 0, 2, 2, 0, 0, 0])).toBeCloseTo(0.8, 9);
    const pt = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
    const curve = [pt(0, 0.5, 0.9, 100), pt(0.3, 0.88, 0.7, 60), pt(0.4, 0.92, 0.6, 50)];
    expect(labelOperatingPoint(curve)).toEqual({ threshold: 0.4, point: curve[2] });
    const agent = axisScores({ accuracy: 0.4, robustness: null, self_labeling: 0.7, calibration: null, localization: 0.45 });
    expect([scoreTotal(agent), axisShares(agent).robustness, axisShares(agent).accuracy]).toEqual([expect.closeTo((100 * (0.35 * 0.4 + 0.2 * 0.7 + 0.1 * 0.45)) / 0.65, 9), 0, expect.closeTo(0.35 / 0.65, 9)]);
  });
});
